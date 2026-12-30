"""
Diagonal gates, represented by a decomposition of their magic state.

A diagonal gate D on n qubits is given by its magic state D|+...+>, written as a linear
combination of normalized stabilizer states. Each stabilizer state is represented by a
list of H, X and CX gates that prepares it from |0...0>.

The gates whose name contains X are lists of gates: a diagonal gate that is conjugated by
Hadamard gates on the target. In all gates, the last qubit in 'bits' is the target.
"""

import cmath
import itertools
import math
from dataclasses import dataclass

from hlqsim.stabilizer.gates import CXGate, HGate, XGate


@dataclass
class DiagonalGate:
    qubits: list[int]
    # the terms (coefficient, preparation circuit) of the magic state
    magic_state: list[tuple[complex, list]]


# conjugating a (controlled) Z gate on the target yields a (controlled) X gate
def conjugate_by_h(gates: list, target: int) -> list:
    return [HGate(target)] + gates + [HGate(target)]


def _uniform_superposition(bitcnt):
    return [HGate(t) for t in range(bitcnt)]


# Returns the basis state \ket{bitstring}
def _basis_state_encoding(bitstring: str):
    return [XGate(t) for t in range(len(bitstring)) if bitstring[t] == "1"]


# Returns the normalized state (\ket{s1} + \ket{s2}) / sqrt(2)
def _basis_state_encoding_two(s1: str, s2: str):
    if s1 == s2:
        return _basis_state_encoding(s1)

    differing_idx = -1
    # find differing index
    for i, (c1, c2) in enumerate(zip(s1, s2)):
        if c1 != c2:
            differing_idx = i
            break

    if s1[differing_idx] == "1":
        s1, s2 = (s2, s1)  # swap

    # now, c1[i] = "0" and c2[i] = "1"

    circuit = []
    circuit.append(HGate(differing_idx))
    for i, (c1, c2) in enumerate(zip(s1, s2)):
        if i == differing_idx:
            continue

        if c1 != c2:
            circuit.append(CXGate(i, differing_idx))

        if c1 == "1":
            circuit.append(XGate(i))

    return circuit


# C^k Rz(theta) gate
# the last element in 'bits' is the target bit.
def CkRzGate(bits: list, theta):
    m1 = _uniform_superposition(len(bits))
    c1 = 1

    m2 = _basis_state_encoding("1" * len(bits))
    c2 = (cmath.exp(1j * theta) - 1) / (2 ** (len(bits) / 2.0))

    return DiagonalGate(bits, [(c1, m1), (c2, m2)])


# C^k Z gate
def CkZGate(bits: list):
    return CkRzGate(bits, math.pi)


def CkXGate(bits: list):
    return conjugate_by_h([CkRzGate(bits, math.pi)], bits[-1])


# C varphi Rz(theta) gate
def C_phi_RzGate(bits: list, theta, phi_truth_table_string: str):
    m1 = _uniform_superposition(len(bits))
    c1 = 1

    magic_state = [(c1, m1)]
    phi_domain_size = len(bits) - 1  # input bits over phi

    pairs_of_nonzero_indices = _make_pairs_of_nonzero_indices(
        phi_domain_size, phi_truth_table_string
    )

    # the magic states are normalized, so the scaling factor makes every nonzero entry
    # (e^{i*theta} - 1) times an entry of the uniform superposition
    c2 = (cmath.exp(1j * theta) - 1) / (2 ** (len(bits) / 2.0))

    for s1, s2 in pairs_of_nonzero_indices:
        m2 = _basis_state_encoding_two(
            s1 + "1", s2 + "1"
        )  # append with a "1" to handle target bit
        # a pair of distinct basis states has norm sqrt(2) before normalization
        pair_norm = 1 if s1 == s2 else math.sqrt(2)
        magic_state.append((c2 * pair_norm, m2))

    return DiagonalGate(bits, magic_state)


def _make_pairs_of_nonzero_indices(domain_size: int, truth_table_string: str):
    pairs_of_nonzero_indices = []
    singleton = None
    for i, val in enumerate(truth_table_string):
        # phi(x_bin)=val
        if val != "1":
            continue

        x_bin = format(i, f"0{domain_size}b")

        if singleton is None:
            singleton = x_bin
        else:
            pairs_of_nonzero_indices.append((singleton, x_bin))
            singleton = None

    if singleton is not None:
        pairs_of_nonzero_indices.append((singleton, singleton))

    return pairs_of_nonzero_indices


# C_varphi X gate where varphi(x) = 1 iff no block of x equals its pattern, i.e.
# varphi is a CNF formula over disjoint variables with one clause per pattern.
# By inclusion-exclusion, varphi is a signed sum over subsets of the patterns.
def C_phi_XGateCNF(bits, CNF_pattern: list[str]):
    magic_state = [(1, _uniform_superposition(len(bits)))]

    # build magic state
    for combo in itertools.product([True, False], repeat=len(CNF_pattern)):
        target_offset = len(bits) - 1
        entry_in_magic_state = [XGate(target_offset)]
        fixed_bits = 1  # bits that are not in superposition
        offset = 0
        for pattern, is_included in zip(CNF_pattern, combo):
            for j, value in enumerate(pattern):
                if not is_included:
                    entry_in_magic_state.append(HGate(offset + j))
                elif value == "1":
                    entry_in_magic_state.append(XGate(offset + j))

            if is_included:
                fixed_bits += len(pattern)
            offset += len(pattern)

        # -2 = e^{i*pi} - 1
        coefficient = -2 * (-1) ** sum(combo) / (2 ** (fixed_bits / 2.0))
        magic_state.append((coefficient, entry_in_magic_state))

    return conjugate_by_h([DiagonalGate(bits, magic_state)], bits[-1])


def C_phi_XGateSingleTrueEntry(bits: list, placement_of_one: str):
    if len(placement_of_one) != len(bits) - 1:
        raise ValueError("placement_of_one needs one entry per control bit")

    c2 = -2 / (2 ** (len(bits) / 2.0))  # -2 = e^{i*pi} - 1

    magic_state = [
        (1, _uniform_superposition(len(bits))),
        (c2, _basis_state_encoding(placement_of_one + "1")),
    ]

    return conjugate_by_h([DiagonalGate(bits, magic_state)], bits[-1])


def C_phi_XGate(bits: list, phi_truth_table_string: str):
    return conjugate_by_h(
        [C_phi_RzGate(bits, math.pi, phi_truth_table_string)], bits[-1]
    )


# applies diag(e^{i*angle_0}, e^{i*angle_1}) to the target if all controls are 1
def controlled_diagonal(bits: list, angle_0: float, angle_1: float) -> DiagonalGate:
    scale = 2 ** (len(bits) / 2.0)
    magic_state = [(1, _uniform_superposition(len(bits)))]
    for target_value, angle in (("0", angle_0), ("1", angle_1)):
        entry = _basis_state_encoding("1" * (len(bits) - 1) + target_value)
        coefficient = (cmath.exp(1j * angle) - 1) / scale
        if abs(coefficient) * scale > 1e-12:
            magic_state.append((coefficient, entry))
    return DiagonalGate(bits, magic_state)
