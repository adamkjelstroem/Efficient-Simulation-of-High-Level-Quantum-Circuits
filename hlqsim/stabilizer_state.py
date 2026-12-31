"""
Stabilizer states as quadratic form expansions.

A stabilizer state on n qubits is represented as a sum over the values of k <= n binary
variables y,

    e^{i*pi*w/4} 2^{e/2} sum_y i^{f(y)} |A y + b>,

where A is a binary matrix, b is a binary vector, and f is a quadratic form,

    f(y) = sum_j L_j y_j + 2 sum_{i<j} Q_ij y_i y_j    (mod 4).

Each gate corresponds to a simple change of this expression. A Hadamard gate introduces a
new variable, after which a variable may no longer affect any qubit. Such a variable is
eliminated by carrying out the sum over its values.

Eliminations are cheap due to the following invariant: each variable j has a pivot qubit,
whose value is y_j, possibly flipped. The rows of A thus contain all unit vectors, so
different values of y yield different basis states, and amplitudes can be read off.

This representation is studied by de Beaudrap and Herbert, "Fast Stabiliser Simulation
with Quadratic Form Expansions", Quantum 6, 803 (2022).

Vectors of bits are stored as integers, where bit i is entry i. All numbers are integers,
so states are represented exactly.
"""

import cmath
import math


def _bits(mask: int):
    """The indices of the bits of 'mask' that are 1."""
    while mask:
        lowest = mask & -mask
        yield lowest.bit_length() - 1
        mask ^= lowest


class StabilizerState:
    def __init__(self, qubits: int):
        """The state |0...0>."""
        self.qubits = qubits
        self.is_zero = False  # whether this is the zero vector, due to a projection
        self.eighth_turns = 0  # w
        self.half_exponent = 0  # e

        self.rows = [0] * qubits  # the rows of A, as sets of variables
        self.offset = [0] * qubits  # b

        # the following are indexed by variable
        self.columns = {}  # the columns of A, as sets of qubits
        self.linear = {}  # L
        self.quadratic = {}  # the rows of Q, as a symmetric matrix with a zero diagonal
        self.pivot = {}
        self._unused_variables = []

    # ---- gates

    def x(self, qubit: int):
        self.offset[qubit] ^= 1

    def cx(self, control: int, target: int):
        # this may change the row of a pivot, in which case we restore the invariant
        variable = self._variable_with_pivot(target)
        self._add_to_row(target, self.rows[control])
        self.offset[target] ^= self.offset[control]
        if variable is not None and self.rows[target] != 1 << variable:
            self._find_pivot(variable)

    def s(self, qubit: int):
        self._add_phase(1, self.rows[qubit], self.offset[qubit])

    def h(self, qubit: int):
        # H maps |u> to the sum of (-1)^{u z} |z> / sqrt(2) over z, a new variable
        row, offset = self.rows[qubit], self.offset[qubit]
        old_variable = self._variable_with_pivot(qubit)
        self._add_to_row(qubit, row)  # clear the row
        self.offset[qubit] = 0

        z = self._new_variable(pivot=qubit)
        self._add_to_row(qubit, 1 << z)
        self.linear[z] = 2 * offset
        self._toggle_products(1 << z, row)
        self.half_exponent -= 1

        if old_variable is not None:
            if self.columns[old_variable]:
                self._find_pivot(old_variable)
            else:
                self._sum_over(old_variable)

    def project_to_zero(self, qubit: int):
        """Applies |0><0| to the qubit, without normalizing the state."""
        self._impose(self.rows[qubit], self.offset[qubit])

    # ---- amplitudes

    def amplitude(self, x: list[int]) -> complex:
        """The coefficient of the basis state |x>."""
        if self.is_zero:
            return 0

        y = 0
        for variable, qubit in self.pivot.items():
            if x[qubit] ^ self.offset[qubit]:
                y |= 1 << variable

        for row, offset, value in zip(self.rows, self.offset, x):
            if (row & y).bit_count() % 2 ^ offset != value:
                return 0

        # each pair of variables is counted twice, which gives the factor 2
        phase = sum(
            self.linear[j] + (self.quadratic[j] & y).bit_count() for j in _bits(y)
        )
        angle = (self.eighth_turns + 2 * phase) % 8 * math.pi / 4
        return cmath.exp(1j * angle) * 2 ** (self.half_exponent / 2)

    # ---- variables

    def _new_variable(self, pivot: int) -> int:
        if self._unused_variables:
            variable = self._unused_variables.pop()
        else:
            variable = len(self.pivot)
        self.columns[variable] = 0
        self.linear[variable] = 0
        self.quadratic[variable] = 0
        self.pivot[variable] = pivot
        return variable

    def _delete_variable(self, variable: int):
        """Deletes a variable that does not occur in the expression."""
        for by_variable in (self.columns, self.linear, self.quadratic, self.pivot):
            del by_variable[variable]
        self._unused_variables.append(variable)

    def _variable_with_pivot(self, qubit: int) -> int | None:
        row = self.rows[qubit]
        if row.bit_count() == 1:
            variable = row.bit_length() - 1
            if self.pivot[variable] == qubit:
                return variable
        return None

    def _find_pivot(self, variable: int):
        """Changes variables such that some qubit is a pivot for the given variable."""
        # prefer the qubit with the simplest row
        qubit = min(
            _bits(self.columns[variable]), key=lambda q: self.rows[q].bit_count()
        )
        self.pivot[variable] = qubit
        if self.rows[qubit] != 1 << variable:
            # the new variable is the value of the row, and y = row + (rest of the row)
            self._substitute(variable, self.rows[qubit], 0)

    # ---- changes to the expression, which preserve the state unless stated otherwise

    def _add_to_row(self, qubit: int, variables: int):
        """Adds the variables to a row of A. This changes the state."""
        self.rows[qubit] ^= variables
        for j in _bits(variables):
            self.columns[j] ^= 1 << qubit

    def _add_phase(self, factor: int, variables: int, offset: int):
        """Adds factor * (offset + sum of variables mod 2) to f. Changes the state."""
        if offset:  # the parity is 1 - (sum of variables mod 2)
            self.eighth_turns += 2 * factor
            factor = -factor

        # mod 4, the parity of a set of bits is their sum minus twice the sum over pairs
        for j in _bits(variables):
            self.linear[j] = (self.linear[j] + factor) % 4
            if factor % 2:
                self.quadratic[j] ^= variables ^ (1 << j)

    def _toggle_products(self, left: int, right: int):
        """Adds 2 * (sum of left) * (sum of right) to f. This changes the state."""
        for j in _bits(left & right):  # y_j^2 = y_j
            self.linear[j] = (self.linear[j] + 2) % 4
        for j in _bits(left):
            self.quadratic[j] ^= right & ~(1 << j)
        for j in _bits(right):
            self.quadratic[j] ^= left & ~(1 << j)

    def _substitute(self, variable: int, variables: int, offset: int):
        """
        Replaces a variable by offset + the sum of the given variables.

        If the variable itself is among these, it denotes the new variable of a
        reparametrization of the sum.
        """
        # remove all occurrences of the variable
        bit = 1 << variable
        qubits = self.columns[variable]
        factor = self.linear[variable]
        neighbors = self.quadratic[variable]
        self.columns[variable] = 0
        self.linear[variable] = 0
        self.quadratic[variable] = 0
        for j in _bits(neighbors):
            self.quadratic[j] ^= bit

        # insert the new expression in their place
        for qubit in _bits(qubits):
            self.rows[qubit] ^= bit ^ variables
            self.offset[qubit] ^= offset
        for j in _bits(variables):
            self.columns[j] ^= qubits
        self._add_phase(factor, variables, offset)
        self._toggle_products(variables, neighbors)
        if offset:
            for j in _bits(neighbors):
                self.linear[j] = (self.linear[j] + 2) % 4

    def _impose(self, variables: int, offset: int):
        """Removes the terms where offset + the sum of variables is 1 mod 2."""
        if variables == 0:
            if offset:
                self.is_zero = True
            return

        variable = variables.bit_length() - 1
        self._substitute(variable, variables ^ (1 << variable), offset)
        self._delete_variable(variable)

    def _sum_over(self, variable: int):
        """Eliminates a variable that does not affect any qubit."""
        factor = self.linear[variable]
        neighbors = self.quadratic[variable]
        self.linear[variable] = 0
        self.quadratic[variable] = 0
        for j in _bits(neighbors):
            self.quadratic[j] ^= 1 << variable
        self._delete_variable(variable)

        # with u the sum of the neighbors, the sum over the variable is
        #   1 + i^factor (-1)^u
        if factor % 2 == 0:  # 2 if u = factor / 2 mod 2, and 0 otherwise
            self.half_exponent += 2
            self._impose(neighbors, factor // 2)
        else:  # sqrt(2) e^{+-i*pi/4} i^{-factor * (u mod 2)}
            self.half_exponent += 1
            self.eighth_turns += 1 if factor == 1 else -1
            self._add_phase(-factor, neighbors, 0)
