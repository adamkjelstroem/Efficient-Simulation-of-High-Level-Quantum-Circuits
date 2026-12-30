"""Compares the simulator to exact state vectors on small circuits."""

import itertools
import math
import random

import numpy as np
import pytest
import qiskit.qasm2 as qasm
from qiskit import QuantumCircuit
from qiskit.circuit.library import RZGate, UGate, XGate
from qiskit.quantum_info import Statevector

import hlqsim


def bitstrings(n):
    return list(itertools.product([0, 1], repeat=n))


def simulate_all(circuit, n):
    return np.array([hlqsim.simulate(circuit, list(b)) for b in bitstrings(n)])


def statevector(circuit):
    # Qiskit puts qubit 0 last, the simulator puts it first
    return Statevector(circuit.reverse_bits()).data


def assert_equal_up_to_global_phase(actual, expected):
    overlap = np.vdot(expected, actual)
    assert abs(overlap) == pytest.approx(1, abs=1e-8)
    np.testing.assert_allclose(actual, overlap / abs(overlap) * expected, atol=1e-8)


def check(circuit):
    internal, n = hlqsim.from_qiskit(circuit)
    assert n == circuit.num_qubits
    assert_equal_up_to_global_phase(simulate_all(internal, n), statevector(circuit))


# prepares a state without symmetries, such that errors in any gate are visible
def generic_state(n):
    circuit = QuantumCircuit(n)
    for i in range(n):
        circuit.h(i)
        circuit.s(i)
        if i > 0:
            circuit.cx(i - 1, i)
    circuit.p(0.4, 0)
    circuit.h(0)
    return circuit


GATES = {
    "id": (1, lambda q: q.id(0)),
    "x": (1, lambda q: q.x(0)),
    "y": (1, lambda q: q.y(0)),
    "z": (1, lambda q: q.z(0)),
    "s": (1, lambda q: q.s(0)),
    "sdg": (1, lambda q: q.sdg(0)),
    "t": (1, lambda q: q.t(0)),
    "tdg": (1, lambda q: q.tdg(0)),
    "sx": (1, lambda q: q.sx(0)),
    "sxdg": (1, lambda q: q.sxdg(0)),
    "p": (1, lambda q: q.p(0.7, 0)),
    "rx": (1, lambda q: q.rx(0.7, 0)),
    "ry": (1, lambda q: q.ry(0.7, 0)),
    "rz": (1, lambda q: q.rz(0.7, 0)),
    "u": (1, lambda q: q.u(0.3, 0.5, 0.9, 0)),
    "u, theta=0": (1, lambda q: q.u(0, 0.5, 0.9, 0)),
    "cx": (2, lambda q: q.cx(1, 0)),
    "cz": (2, lambda q: q.cz(0, 1)),
    "cs": (2, lambda q: q.cs(0, 1)),
    "cp": (2, lambda q: q.cp(0.7, 0, 1)),
    "crz": (2, lambda q: q.crz(0.7, 0, 1)),
    "cry": (2, lambda q: q.cry(0.7, 0, 1)),
    "swap": (2, lambda q: q.swap(0, 1)),
    "cu": (2, lambda q: q.cu(0.3, 0.5, 0.9, 0.2, 0, 1)),
    "cu, phi=0": (2, lambda q: q.cu(0.3, 0, 0.9, 0, 0, 1)),
    "cx, open control": (2, lambda q: q.cx(0, 1, ctrl_state=0)),
    "ccx": (3, lambda q: q.ccx(2, 0, 1)),
    "ccx, open control": (3, lambda q: q.ccx(0, 1, 2, ctrl_state="01")),
    "ccz": (3, lambda q: q.ccz(0, 1, 2)),
    "ccrz": (3, lambda q: q.append(RZGate(0.7).control(2), [0, 1, 2])),
    "ccu": (3, lambda q: q.append(UGate(0.3, 0.5, 0.9).control(2), [0, 1, 2])),
    "mcx": (4, lambda q: q.mcx([0, 1, 3], 2)),
    "mcp": (4, lambda q: q.mcp(0.7, [0, 1, 2], 3)),
    "mcx, open control": (
        4,
        lambda q: q.append(XGate().control(3, ctrl_state=5), [0, 1, 2, 3]),
    ),
}


@pytest.mark.parametrize("name", GATES)
@pytest.mark.parametrize("via_qasm", [False, True])
def test_single_gate(name, via_qasm):
    n, apply = GATES[name]
    circuit = generic_state(n)
    apply(circuit)
    if via_qasm:  # the benchmarks are stored as QASM files
        circuit = QuantumCircuit.from_qasm_str(qasm.dumps(circuit))
    check(circuit)


@pytest.mark.parametrize("non_clifford_gates", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_random_circuit(non_clifford_gates, seed):
    rng = random.Random(100 * non_clifford_gates + seed)
    n = 3
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    for _ in range(non_clifford_gates):
        if rng.random() < 0.5:
            circuit.ccx(*rng.sample(range(n), 3))
        else:
            circuit.p(rng.uniform(0.2, 1.4), rng.randrange(n))
        for i in range(n):
            if rng.random() < 0.6:
                circuit.h(i)
        circuit.cx(*rng.sample(range(n), 2))
    check(circuit)


def test_idle_qubits_are_counted():
    circuit = QuantumCircuit(3)
    circuit.h(0)
    check(circuit)


def test_unsupported_instruction_raises():
    circuit = QuantumCircuit(1)
    circuit.reset(0)
    with pytest.raises(NotImplementedError):
        hlqsim.from_qiskit(circuit)


# the state after applying C_phi X to a uniform superposition over the inputs, with
# the target in the state cos(0.3)|0> + sin(0.3)|1> up to phases
def check_oracle(oracle_gates, inputs, phi):
    n = inputs + 1
    prepare = QuantumCircuit(n)
    prepare.h(range(n))
    prepare.p(0.6, inputs)
    prepare.h(inputs)
    before = statevector(prepare).reshape(-1, 2)
    expected = np.array(
        [row[::-1] if phi(x) else row for x, row in zip(bitstrings(inputs), before)]
    ).flatten()

    circuit = hlqsim.from_qiskit(prepare)[0] + oracle_gates
    assert_equal_up_to_global_phase(simulate_all(circuit, n), expected)


@pytest.mark.parametrize(
    "truth_table", ["0000", "0001", "0110", "1011", "00010111", "01101001", "11111111"]
)
def test_truth_table_oracle(truth_table):
    inputs = int(math.log2(len(truth_table)))
    check_oracle(
        hlqsim.C_phi_XGate(list(range(inputs + 1)), truth_table),
        inputs,
        lambda x: truth_table[int("".join(map(str, x)), 2)] == "1",
    )


@pytest.mark.parametrize("entry", ["000", "010", "111"])
def test_single_true_entry_oracle(entry):
    check_oracle(
        hlqsim.C_phi_XGateSingleTrueEntry([0, 1, 2, 3], entry),
        3,
        lambda x: "".join(map(str, x)) == entry,
    )


def test_single_true_entry_oracle_rejects_wrong_length():
    with pytest.raises(ValueError):
        hlqsim.C_phi_XGateSingleTrueEntry([0, 1, 2], "111")


@pytest.mark.parametrize("patterns", [["01"], ["0", "1"], ["01", "1"], ["0", "1", "0"]])
def test_cnf_oracle(patterns):
    inputs = sum(map(len, patterns))

    def phi(x):
        bits = iter(map(str, x))
        blocks = ["".join(next(bits) for _ in p) for p in patterns]
        return all(block != p for block, p in zip(blocks, patterns))

    check_oracle(hlqsim.C_phi_XGateCNF(list(range(inputs + 1)), patterns), inputs, phi)


# amplitudes of circuits on many qubits must not underflow
def test_large_gates():
    n = 600
    ones = "1" * (n - 1)
    circuit = [hlqsim.XGate(i) for i in range(n - 1)]
    for _ in range(3):
        circuit += hlqsim.CkXGate(list(range(n)))
    assert hlqsim.simulate(circuit, ones + "1") == pytest.approx(1)
    assert hlqsim.simulate(circuit, ones + "0") == pytest.approx(0, abs=1e-8)


def test_timeout():
    circuit = hlqsim.CkXGate([0, 1, 2]) * 20
    with pytest.raises(TimeoutError):
        hlqsim.simulate(circuit, "000", timeout=0.1)
