# performs phase-sensitive Stabilizer simulation


#! /usr/bin/env python3
from __future__ import annotations

import numpy as np
import itertools
from itertools import product
import time

from measurement import MeasurementOutcome
from chstate import CHState
from qiskit.quantum_info import Statevector
from gates.cliffords import (
    CXGate,
    HGate,
    PauliZProjector,
    CompositeCliffordGate,
    XGate,
    SGate,
)

from qiskit import QuantumCircuit as QiskitQC
import re
import math

from multiprocessing import Pool

RES_ERR = -200


# convert from qiskit format to the internal format
def from_qiskit(input: QiskitQC) -> tuple[list, int]:

    output = []
    n = 0
    for el in input.data:
        op_name = el.operation.name
        indices = [x._index for x in el.qubits]
        n = max(indices + [n])

        if op_name == "cx":
            control = indices[0]
            target = indices[1]

            output.append(CXGate(target, control))  # NOTE yes, it /should/ be flipped
        elif op_name == "x":
            output.append(XGate(indices[0]))
        elif op_name == "h":
            output.append(HGate(indices[0]))
        elif (
            re.match(r"c\d*rz", op_name) is not None
            or op_name == "crz"
            or op_name == "ccrz"
            or op_name == "cz"
            or op_name == "u1"
        ):  # C^k Rz gate
            output.append(CkRzGate(indices, el.operation.params[0]))
        elif op_name == "u2":
            output = output + _CkU(
                indices,
                el.operation.params[0],
                el.operation.params[1],
                0,
            )
        elif (
            re.match(r"c\d*u", op_name) is not None
            or op_name == "cu"
            or op_name == "ccu"
            or op_name == "u"
            or op_name == "u3"
        ):  # C^k U gate
            # decompose C^k U into constituent parts
            output = output + _CkU(
                indices,
                el.operation.params[0],
                el.operation.params[1],
                el.operation.params[2],
            )
        elif op_name == "p" or op_name == "rz":  # R_z(angle)
            # NOTE these two are equivalent up to global phase, which is good enough for us
            angle = el.operation.params[0]

            # we prefer S gates, obviously
            if angle == math.pi / 2:
                output.append(SGate(indices[0]))
            elif angle == math.pi:
                output.append(SGate(indices[0]))
                output.append(SGate(indices[0]))
            elif angle == 3 * math.pi / 2:
                output.append(SGate(indices[0]))
                output.append(SGate(indices[0]))
                output.append(SGate(indices[0]))
            else:
                output.append(CkRzGate(indices, angle))
        elif op_name == "sx":  # sqrt(X) = HSH
            output.append(HGate(indices[0]))
            output.append(SGate(indices[0]))
            output.append(HGate(indices[0]))
        elif (
            op_name == "ccx" or op_name.startswith("ccx_") or op_name.startswith("mcx_")
        ):
            # C^k X gate
            # = H C^k Rz(pi) H
            output.append(HGate(indices[-1]))
            output.append(CkRzGate(indices, math.pi))
            output.append(HGate(indices[-1]))
        else:
            # TODO extend to parse other gates as well
            print("ERROR: instruction not recognized: ", op_name, el.operation, indices)

    return output, n + 1


def _CkU(indices, alpha, beta, gamma):
    output = []

    if False:
        # output.append(CkRzGate(indices, math.pi*.25))
        # U3(θ,ϕ,λ)= P(ϕ+π) sqrt(X)  P(θ+π) sqrt(X) P(λ)

        output.append(CkRzGate(indices, alpha + math.pi))

        # sqrt X
        output.append(HGate(indices[-1]))
        output.append(SGate(indices[-1]))
        output.append(HGate(indices[-1]))

        output.append(CkRzGate(indices, beta + math.pi))

        # sqrt X
        output.append(HGate(indices[-1]))
        output.append(SGate(indices[-1]))
        output.append(HGate(indices[-1]))

        output.append(CkRzGate(indices, gamma))
    else:
        if alpha != 0:  # CkRz(0) = I
            output.append(CkRzGate(indices, alpha))
        if beta != 0:
            output.append(HGate(indices[-1]))
            output.append(CkRzGate(indices, beta))
            output.append(HGate(indices[-1]))
        if gamma != 0:
            output.append(CkRzGate(indices, gamma))

    return output


# reconstruct state as vector. ATTN: runs in time 2^n
def as_vector(state):
    reconstructed_vector = np.zeros(
        2 ** (state.N), dtype=complex
    )  # we give the dtype, otherwise numpy throws away the imaginary part
    for i, t in enumerate(itertools.product([0, 1], repeat=state.N)):
        reconstructed_vector[i] = state | MeasurementOutcome(
            np.array(t, dtype=np.uint8)
        )
    return reconstructed_vector


def print_vector(v):
    entries = sum(1 if k != 0 else 0 for k in v)
    # normalizer = np.sqrt(entries)
    # normalized = [k * normalizer for k in v]

    print(
        "$",
        Statevector(v).draw(output="latex_source").replace("\\rangle", ">"),
        "$ entries: ",
        entries,
    )


# ATTN: runs in time 2^n
def print_state(state):
    print_vector(as_vector(state))


def DiagonalGate(qubits: list, diagonal_magic_state: list[tuple[complex, list]]):
    return {"name": "diagonal", "qubits": qubits, "magic": diagonal_magic_state}


# Ck Z gate:
def CkZGate(bits):
    return CkRzGate(bits, math.pi)


def _uniform_superposition(bitcnt):
    return [HGate(t) for t in range(bitcnt)]


# Returns the basis state \ket{bitstring}
def _basis_state_encoding(bitstring: str):
    return [XGate(t) for t in range(len(bitstring)) if bitstring[t] == "1"]


# returns the state ket{s1}+\ket{s2}
def basis_state_encoding_two(s1: str, s2: str):
    if s1 == s2:
        return _basis_state_encoding(s1)

    differing_idx = -1
    # find differing index
    for i, (c1, c2) in enumerate(zip(s1, s2)):
        if c1 != c2:
            differing_idx = i

    if c1[i] == "1":
        # swap
        tmp = c1
        c1 = c2
        c2 = tmp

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
    c2 = (math.cos(theta) + 1j * math.sin(theta) - 1) / (2 ** (len(bits) / 2.0))
    # NOTE we might not need the scaling factor as we use projective measurements?

    # print("CkRz GATE angle=", theta, "c2=", c2)

    return DiagonalGate(bits, [(c1, m1), (c2, m2)])


def CkXGate(bits: list):
    return to_X_gate(CkRzGate(bits, math.pi), bits[-1])


# C varphi Rz(theta) gate
def C_phi_RzGate(bits: list, theta, phi_truth_table_string: str):
    m1 = _uniform_superposition(len(bits))
    c1 = 1

    magic_state = [(c1, m1)]
    phi_domain_size = len(bits) - 1  # input bits over phi
    for i, val in enumerate(phi_truth_table_string):
        # phi(x_bin)=val
        if val != "1":
            continue

        x_bin = _int_to_zero_prefixed_bin(i, phi_domain_size)

        m2 = _basis_state_encoding(
            x_bin + "1"
        )  # append with a "1" to handle target bit
        c2 = (math.cos(theta) + 1j * math.sin(theta) - 1) / (2 * (len(bits) / 2.0))
        magic_state.append((c2, m2))
        # NOTE we might not need the scaling factor as we use projective measurements?

    return DiagonalGate(bits, magic_state)


def _make_pairs_of_nonzero_indices(domain_size: int, truth_table_string: str):
    pairs_of_nonzero_indices = []
    singleton = None
    for i, val in enumerate(truth_table_string):
        # phi(x_bin)=val
        if val != "1":
            continue

        x_bin = _int_to_zero_prefixed_bin(i, domain_size)

        if singleton is None:
            singleton = x_bin
        else:
            pairs_of_nonzero_indices.append((singleton, x_bin))
            singleton = None

    if singleton is not None:
        pairs_of_nonzero_indices.append(singleton, singleton)

    return pairs_of_nonzero_indices


def _int_to_zero_prefixed_bin(val: int, final_length: int):
    in_bin = bin(val)
    in_bin = in_bin[2:]  # trim away "0b" prefix

    in_bin = (
        "0" * (final_length - len(in_bin)) + in_bin
    )  # pad x_bin with zeros as necessary
    return in_bin


def C_phi_XGateCNF(bits, CNF_pattern: list[str]):
    c2 = (-1) / (2 * (len(bits) / 2.0))

    magic_state = [(1, _uniform_superposition(len(bits)))]

    # build magic state
    for combo in itertools.product([True, False], repeat=len(CNF_pattern)):
        entry_in_magic_state = []
        offset = 0
        for i, is_included in enumerate(combo):
            if is_included:
                for j in range(len(CNF_pattern[i])):
                    if CNF_pattern[i][j] != "1":
                        entry_in_magic_state.append(XGate(offset + j))
            else:
                for j in range(len(CNF_pattern[i])):
                    entry_in_magic_state.append(HGate(offset + j))

            offset += len(CNF_pattern[i])

        magic_state.append((c2, entry_in_magic_state))

    return to_X_gate(
        DiagonalGate(bits, magic_state),
        bits[-1],
    ) + [
        XGate(bits[-1]),
    ]


def C_phi_XGateSingleTrueEntry(bits: list, placement_of_one: str):
    c2 = (-1) / (2 * (len(bits) / 2.0))

    magic_state = [
        (1, _uniform_superposition(len(bits))),
        (c2, _basis_state_encoding(placement_of_one + "1")),
    ]

    return to_X_gate(
        DiagonalGate(bits, magic_state),
        bits[-1],
    )


def to_X_gate(Z_gate, target_bit):
    return [
        HGate(target_bit),
        Z_gate,
        HGate(target_bit),
    ]


def C_phi_XGate(bits: list, phi_truth_table_string: str):
    return to_X_gate(C_phi_RzGate(bits, math.pi, phi_truth_table_string), bits[-1])


def forced_measurement(target, value):
    return PauliZProjector(target, value)


# diagonal gate using forced measurements cf Kjelstrøm et al. 2024
# magic_state is a list of the qubits initialized to the magic state to be consumed when applying the gate.
def construct_diagonalGate(
    targets: list, magic_state_init: list, n: int, aux_eq_1: int
):
    gates = []

    # init magic state
    for gate in magic_state_init:
        if "C" in str(gate):
            # controlled gate
            name, target, control = gate.data()
        else:
            name, target = gate.data()
        if name == "H":
            # hadamard
            gates.append(HGate(target + n))
            # print("H(",bit+n,")")
        elif name == "X":
            # NOTE applying X gates somehow doesn't work, so we'll just apply a CX using the aux bit instead
            gates.append(CXGate(target + n, aux_eq_1))
            # print("X(",bit+n,")")
        elif name == "CX":
            gates.append(CXGate(target + n, control + n))
        else:
            print("ERROR - not implemented:", gate)

    # CX
    for o, t in enumerate(targets):
        target = o + n
        gates.append(CXGate(target, t))

    # forced measurement of magic state bits
    for o in range(len(targets)):
        gates.append(forced_measurement(0 + n, 0))

    return CompositeCliffordGate(gates, name="diagonal")


def _single_iteration_zipped(zipped):
    (circuit, n, sum_n, magic_lengths, coefficient_of_interest) = zipped[0]
    combination = zipped[1:]
    return _simulate_single_decomposition(
        combination, circuit, n, sum_n, magic_lengths, coefficient_of_interest
    )


# combination is the combination of magic state decompositions for this iteration
# circuit is the circuit to run
# n is the number of qubits in the circuit
# k is the max over magic state qubits
# coefficient_of_interest is the coefficient of interest
def _simulate_single_decomposition(
    combination: list[tuple[complex, list]],
    circuit: list,
    n: int,
    k: int,
    coefficient_of_interest: list,
):
    # print(combination)
    # print()

    # build magic constant
    const = 1
    for c, _ in combination:
        const = const * c

    # print("")
    # print("**Simulating a single iteration: for ",coefficient_of_interest, "with const", const, "**")

    # build magic state
    state = CHState.basis(s=[0 for _ in range(n + k)] + [1])

    aux_eq_1 = n + k  # index of the auxiliary bit fixed to 1

    # print("Running on magic state:")
    # print_state(state)
    # now simulate circuit

    diagonal_gate_idx = 0

    # offset = 0
    for gate in circuit:
        # print("applying", gate, "to obtain")
        if isinstance(gate, dict) and gate.get("name") == "diagonal":
            # offset += len(gate.get("qubits"))
            # is diagonal gate!
            target_qubits = gate.get("qubits")
            (_, magic_state_init) = combination[diagonal_gate_idx]

            diagGate = construct_diagonalGate(
                target_qubits, magic_state_init, n, aux_eq_1
            )
            # print("Diagonal gate:",diagGate)
            state = state | diagGate

            diagonal_gate_idx += 1
        elif str(gate).startswith("X"):
            # NOTE applying X gates somehow doesn't work, so we'll just apply a CX using the aux bit instead
            _, bit = gate.data()
            # print("X(",bit,")")
            state = state | CXGate(bit, aux_eq_1)
        else:
            # print(gate)
            state = state | gate

        # print("state after application:")
        # print_state(state)

    # extract information about coefficient on ket0^n
    full_coeff_of_interest = (
        coefficient_of_interest + [0] * k + [1]
    )  # includes magic state bits and aux bit

    # print("final state:")
    # print_state(state) # ATTN: runtime O(2^n)
    # print("full coeff of interest:", full_coeff_of_interest)

    coefficient = MeasurementOutcome(full_coeff_of_interest).applyCH(state)

    contribution = const * coefficient

    # print("const: ", const, "contribution:", "{:.3f} + {:.3f}j".format(contribution.real, contribution.imag))

    return contribution


# circuit is the circuit C to be simulated
# coefficient_of_interest is a bit string x s.t the output is <x | C | 0^n >
def simulate(circuit: list, coefficient_of_interest: list | str, timeout=-1) -> float:
    if not (type(circuit) is list):
        raise TypeError("Variable 'circuit' should be a list")
    # TODO add some healthy sanity checking here

    # also supports representing coefficient_of_interest as a string, i.e. "00" instead of [0,0]
    if type(coefficient_of_interest) is str:
        coefficient_of_interest = [int(c) for c in coefficient_of_interest]

    n = len(coefficient_of_interest)

    # preprocess

    magic_state = []
    k = 0  # max magic state length

    for gate in circuit:
        if isinstance(gate, dict) and gate.get("name") == "diagonal":
            # is diagonal gate!
            magic_length = len(gate.get("qubits"))
            k = max(k, magic_length)

            magic_state.append(gate.get("magic"))

    # simulate

    result = 0

    # to_iter = [[(decomposition, circuit, n, k, coefficient_of_interest)]] + magic_state

    # with Pool(processes=1) as pool:  # Adjust the number of processes as needed
    #    result += sum(pool.map(_single_iteration_zipped, product(*to_iter)))

    product_size = 1
    for x in magic_state:
        product_size = product_size * len(x)

    start_time = time.time()

    NO_EARLY_TIMEOUT = -1
    EARLY_TIMEOUT = 0
    cnt = NO_EARLY_TIMEOUT

    # perform a run-time estimate after this many seconds
    PERFORM_RUNTIME_ESTIMATE_AFTER = 30

    print("early timeout:", cnt == EARLY_TIMEOUT)
    if cnt == EARLY_TIMEOUT:
        print("early timeout after (s):", PERFORM_RUNTIME_ESTIMATE_AFTER)

    print("product size: ", product_size)
    if (
        product_size > 10**10
    ):  # 10^10 is absurdly large, so this is sure to take over 1 hr
        return RES_ERR  # bail out fast

    for decomposition in product(*magic_state):
        if cnt != NO_EARLY_TIMEOUT:
            cnt += 1
        if timeout != NO_EARLY_TIMEOUT and (time.time() - start_time > timeout):
            return RES_ERR

        if cnt != NO_EARLY_TIMEOUT and (
            time.time() - start_time > PERFORM_RUNTIME_ESTIMATE_AFTER
        ):  # 30 secs
            dt = time.time() - start_time
            total_time_estimate_log = (
                math.log(product_size) + math.log(dt) - math.log(cnt)
            )
            print("dt: ", dt)
            print("product_size: ", product_size)
            print("cnt: ", cnt)
            print("total time est: e^", total_time_estimate_log)
            print("total time est (s):", math.exp(total_time_estimate_log))

            if total_time_estimate_log > math.log(60 * 60):  # 1 hr
                return RES_ERR  # timeout
            else:
                # it's realistic to do within 1 hr, so let it run
                cnt = NO_EARLY_TIMEOUT

        contribution = _simulate_single_decomposition(
            decomposition, circuit, n, k, coefficient_of_interest
        )
        result += contribution

    return result
