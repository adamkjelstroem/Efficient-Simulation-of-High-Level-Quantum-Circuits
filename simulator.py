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
import cmath

from multiprocessing import Pool

RES_ERR = -200


# matches e.g. "x", "cx", "ccx_o0", "c3rz", "mcx_4528014672" and "mcphase".
# "_o<number>" is Qiskit's encoding of the control state; a plain numeric suffix is
# added by the QASM exporter to keep names unique.
_GATE_NAME = re.compile(
    r"(?P<controls>mc|c\d+|c*)"
    r"(?P<base>x|z|sdg|s|tdg|t|phase|p|u1|u2|u3|u|rz)"
    r"(?:_o(?P<ctrl_state>\d+))?(?:_\d+)?"
)

# diagonal gates of the form diag(1, e^{i*angle}) with a fixed angle
_FIXED_PHASES = {
    "z": math.pi,
    "s": math.pi / 2,
    "sdg": -math.pi / 2,
    "t": math.pi / 4,
    "tdg": -math.pi / 4,
}


# convert from qiskit format to the internal format
# the result is equal to the input up to global phase
def from_qiskit(input: QiskitQC) -> tuple[list, int]:
    output = []
    for el in input.data:
        qubits = [input.find_bit(q).index for q in el.qubits]
        output += _convert_operation(el.operation, qubits)
    return output, input.num_qubits


def _convert_operation(op, qubits: list) -> list:
    if op.name in ("id", "barrier", "delay"):
        return []
    if op.name == "h":
        return [HGate(qubits[0])]
    if op.name == "y":  # Y = iXZ
        return _phase(qubits, math.pi) + [XGate(qubits[0])]
    if op.name == "sx":  # sqrt(X) = HSH
        return to_X_gate_list(_phase(qubits, math.pi / 2), qubits[0])
    if op.name == "sxdg":
        return to_X_gate_list(_phase(qubits, -math.pi / 2), qubits[0])
    if op.name == "swap":
        a, b = qubits
        return [CXGate(b, a), CXGate(a, b), CXGate(b, a)]

    match = _GATE_NAME.fullmatch(op.name)
    if match is not None and _control_count(match["controls"], qubits) == (
        len(qubits) - 1
    ):
        return _convert_controlled_gate(op, match, qubits)

    # not natively supported, so use the definition of the gate, if there is one
    definition = getattr(op, "definition", None)
    if definition is None:
        raise NotImplementedError(f"unsupported instruction: {op.name}")

    output = []
    for el in definition.data:
        inner = [qubits[definition.find_bit(q).index] for q in el.qubits]
        output += _convert_operation(el.operation, inner)
    return output


def _control_count(prefix: str, qubits: list) -> int:
    if prefix == "mc":
        return len(qubits) - 1
    if prefix[1:].isdigit():
        return int(prefix[1:])
    return len(prefix)


def _convert_controlled_gate(op, match, qubits: list) -> list:
    controls, target = qubits[:-1], qubits[-1]
    base = match["base"]
    params = [float(p) for p in op.params]

    if base == "x":
        output = _controlled_x(controls, target)
    elif base in _FIXED_PHASES:
        output = _phase(qubits, _FIXED_PHASES[base])
    elif base in ("p", "phase", "u1"):
        output = _phase(qubits, params[0])
    elif base == "rz":
        output = _controlled_diagonal(controls, target, -params[0] / 2, params[0] / 2)
    elif base == "u2":
        output = _controlled_u(controls, target, math.pi / 2, *params)
    else:  # u, u3. Qiskit's "cu" has a fourth parameter: a phase on the control
        output = _controlled_u(controls, target, *params)

    # bit i of ctrl_state is the value that control i must have; the default is all ones
    ctrl_state = getattr(op, "ctrl_state", None)
    if ctrl_state is None:
        ctrl_state = match["ctrl_state"]
    if ctrl_state is None:
        return output
    flips = [XGate(c) for i, c in enumerate(controls) if not int(ctrl_state) >> i & 1]
    return flips + output + flips


def _is_multiple(angle: float, unit: float) -> bool:
    return math.isclose(angle / unit, round(angle / unit), abs_tol=1e-12)


# multiplies the all-ones state on 'qubits' by e^{i*angle}
# uses Clifford gates when possible, since these do not increase the circuit rank
def _phase(qubits: list, angle: float) -> list:
    if _is_multiple(angle, 2 * math.pi):
        return []
    if len(qubits) == 1 and _is_multiple(angle, math.pi / 2):
        return [SGate(qubits[0])] * (round(angle / (math.pi / 2)) % 4)
    if len(qubits) == 2 and _is_multiple(angle, math.pi):
        control, target = qubits
        return to_X_gate_list([CXGate(target, control)], target)
    return [CkRzGate(qubits, angle)]


def _controlled_x(controls: list, target: int) -> list:
    if len(controls) == 0:
        return [XGate(target)]
    if len(controls) == 1:
        return [CXGate(target, controls[0])]  # NOTE CXGate takes the target first
    return CkXGate(controls + [target])


# applies diag(e^{i*angle_0}, e^{i*angle_1}) to the target if all controls are 1
def _controlled_diagonal(
    controls: list, target: int, angle_0: float, angle_1: float
) -> list:
    if len(controls) == 0:  # angle_0 is a global phase
        return _phase([target], angle_1 - angle_0)
    if _is_multiple(angle_0, 2 * math.pi):
        return _phase(controls + [target], angle_1)
    if _is_multiple(angle_1 - angle_0, 2 * math.pi):
        return _phase(controls, angle_0)

    # a single diagonal gate with 3 terms, rather than two gates with 2 * 2 terms
    bits = controls + [target]
    scale = 2 ** (len(bits) / 2.0)
    magic_state = [(1, _uniform_superposition(len(bits)))]
    for target_value, angle in (("0", angle_0), ("1", angle_1)):
        if not _is_multiple(angle, 2 * math.pi):
            entry = _basis_state_encoding("1" * len(controls) + target_value)
            magic_state.append(((cmath.exp(1j * angle) - 1) / scale, entry))
    return [DiagonalGate(bits, magic_state)]


# C^k U for U = e^{i*gamma} U(theta, phi, lam), in the convention of Qiskit's UGate:
# U(theta, phi, lam) = e^{-i*theta/2} P(phi) S H P(theta) H S^dagger P(lam)
# S and H need no controls, as they cancel when P(theta) is not applied.
def _controlled_u(
    controls: list,
    target: int,
    theta: float,
    phi: float,
    lam: float,
    gamma: float = 0,
) -> list:
    qubits = controls + [target]
    phase = gamma - theta / 2

    output = _phase(qubits, lam)
    rotation = _phase(qubits, theta)
    if rotation:
        output += _phase([target], -math.pi / 2)
        output += to_X_gate_list(rotation, target)
        output += _phase([target], math.pi / 2)
    return output + _controlled_diagonal(controls, target, phase, phase + phi)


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
        (s1, s2) = (s2, s1)  # swap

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

        x_bin = _int_to_zero_prefixed_bin(i, domain_size)

        if singleton is None:
            singleton = x_bin
        else:
            pairs_of_nonzero_indices.append((singleton, x_bin))
            singleton = None

    if singleton is not None:
        pairs_of_nonzero_indices.append((singleton, singleton))

    return pairs_of_nonzero_indices


def _int_to_zero_prefixed_bin(val: int, final_length: int):
    in_bin = bin(val)
    in_bin = in_bin[2:]  # trim away "0b" prefix

    in_bin = (
        "0" * (final_length - len(in_bin)) + in_bin
    )  # pad x_bin with zeros as necessary
    return in_bin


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

    return to_X_gate(DiagonalGate(bits, magic_state), bits[-1])


def C_phi_XGateSingleTrueEntry(bits: list, placement_of_one: str):
    if len(placement_of_one) != len(bits) - 1:
        raise ValueError("placement_of_one needs one entry per control bit")

    c2 = -2 / (2 ** (len(bits) / 2.0))  # -2 = e^{i*pi} - 1

    magic_state = [
        (1, _uniform_superposition(len(bits))),
        (c2, _basis_state_encoding(placement_of_one + "1")),
    ]

    return to_X_gate(
        DiagonalGate(bits, magic_state),
        bits[-1],
    )


def to_X_gate(Z_gate, target_bit):
    return to_X_gate_list([Z_gate], target_bit)


def to_X_gate_list(Z_gates: list, target_bit):
    return [HGate(target_bit)] + Z_gates + [HGate(target_bit)]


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
        gates.append(forced_measurement(o + n, 0))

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

            # each forced measurement scales the state by 1/sqrt(2); undo this
            state.phase *= 2 ** (len(target_qubits) / 2.0)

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

    print("circuit rank: ", product_size)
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
