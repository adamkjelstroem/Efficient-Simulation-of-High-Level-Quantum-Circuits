"""
Computes single amplitudes of circuits of Clifford gates and diagonal gates.

Each diagonal gate is applied by consuming its magic state: CX gates from the qubits it
acts on to the magic state, followed by projecting the magic state onto |0...0>. As the
magic state is a linear combination of stabilizer states, the amplitude is a linear
combination of amplitudes of stabilizer states, with one term for each way to pick a
stabilizer state per diagonal gate. The number of terms is the circuit rank.
"""

import itertools
import math
import time

from hlqsim.diagonal_gates import DiagonalGate
from hlqsim.stabilizer_state import StabilizerState


# the number of stabilizer circuits that are simulated
def circuit_rank(circuit: list) -> int:
    return math.prod(
        len(gate.magic_state) for gate in circuit if isinstance(gate, DiagonalGate)
    )


# Computes <x|C|0...0> for a circuit C, a list of Clifford gates and diagonal gates, and
# a bit string x, given as a string or a list. Qubit i corresponds to entry i of x.
# Raises a TimeoutError after 'timeout' seconds, if given.
def simulate(circuit: list, x: list | str, timeout: float | None = None) -> complex:
    if not isinstance(circuit, list):
        raise TypeError("the circuit should be a list of gates")
    x = [int(bit) for bit in x]

    diagonal_gates = [gate for gate in circuit if isinstance(gate, DiagonalGate)]

    # all gates use the same qubits for their magic state, as projecting resets them
    magic_qubits = max((len(gate.qubits) for gate in diagonal_gates), default=0)

    start_time = time.monotonic()
    result = 0
    for terms in itertools.product(*(gate.magic_state for gate in diagonal_gates)):
        if timeout is not None and time.monotonic() - start_time > timeout:
            raise TimeoutError
        result += _simulate_term(circuit, terms, x, magic_qubits)
    return result


# 'terms' contains the chosen term of the magic state for each diagonal gate
def _simulate_term(circuit: list, terms: tuple, x: list, magic_qubits: int) -> complex:
    n = len(x)
    state = StabilizerState(n + magic_qubits)
    coefficient = 1

    remaining_terms = iter(terms)
    for gate in circuit:
        if isinstance(gate, DiagonalGate):
            c, preparation = next(remaining_terms)
            coefficient *= c
            # move powers of 2 to the state, where they are stored as an integer, since
            # products of small coefficients are too small for floating point numbers
            _, exponent = math.frexp(abs(coefficient))
            coefficient /= 2.0**exponent
            state.half_exponent += 2 * exponent
            _apply_diagonal_gate(state, gate.qubits, preparation, n)
        else:
            gate.apply(state)

    return coefficient * state.amplitude(x + [0] * magic_qubits)


# applies a diagonal gate using a stabilizer state from its magic state decomposition,
# which is prepared on the qubits from index n
def _apply_diagonal_gate(
    state: StabilizerState, qubits: list, preparation: list, n: int
):
    for gate in preparation:
        gate.apply(state, offset=n)

    for i, qubit in enumerate(qubits):
        state.cx(control=qubit, target=n + i)

    for i in range(len(qubits)):
        state.project_to_zero(n + i)

    # the projections scale the state by 2^(-1/2) per qubit; undo this
    state.half_exponent += len(qubits)
