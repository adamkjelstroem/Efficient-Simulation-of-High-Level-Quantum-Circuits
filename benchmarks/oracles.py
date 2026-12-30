"""Oracles for Boolean functions with 4 or 5 inputs, applied one at a time or chained."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from hlqsim import C_phi_XGate, HGate

# The circuits are from https://github.com/gmeuli/stg-benchmark, which should be cloned
# into the folder stg_benchmarks.
STG_BENCHMARKS = Path(__file__).resolve().parent.parent / "stg_benchmarks"


# a circuit that maps |x>|t>|0> to |x>|t + varphi(x)>|0>, where the last register holds
# the ancillas, i.e. all qubits that are neither inputs nor the target
@dataclass
class Oracle:
    circuit: QuantumCircuit
    inputs: list[int]
    target: int

    @property
    def ancillas(self) -> list[int]:
        used = self.inputs + [self.target]
        return [q for q in range(self.circuit.num_qubits) if q not in used]

    # The truth table of varphi, where the first input is the highest bit of the index.
    # NOTE we read it off the circuit rather than the file name, since most low-qubit
    # circuits compute a different function than the one in their file name.
    def truth_table(self) -> str:
        unitary = Operator(self.circuit).data
        table = ""
        for x in range(2 ** len(self.inputs)):
            x_bits = format(x, f"0{len(self.inputs)}b")
            column = sum(1 << q for q, bit in zip(self.inputs, x_bits) if bit == "1")
            row = int(np.argmax(abs(unitary[:, column])))
            flipped = column ^ (1 << self.target)
            if row not in (column, flipped) or not np.isclose(
                abs(unitary[row, column]), 1
            ):
                raise ValueError("the circuit is not an oracle")
            table += "1" if row == flipped else "0"
        return table


# matches a gate, e.g. "Adjoint ApplyAnd(controls[1], controls[0], anc[0]);"
_QS_GATE = re.compile(r"\s*(Adjoint )?(ApplyAnd|CNOT|X|Z|S|T|H)\s*\(([^)]*)\)\s*;\s*")
_QS_QUBIT = re.compile(r"(controls|anc|qs)\[(\d+)\]|target")


# Parse files from the /stg_benchmarks folder in the .qs file format
def parse_dot_qs_file(file_path) -> Oracle:
    with open(file_path) as f:
        lines = f.readlines()

    # a truth table over n inputs has 2^n bits, i.e. 2^n / 4 hex digits
    input_count = int(math.log2(4 * len(file_path_to_truth_table_hex(file_path))))
    allocated = re.search(r"using\s*\(\s*\w+\s*=\s*Qubit\[(\d+)\]", "".join(lines))
    allocated = int(allocated[1]) if allocated is not None else 0

    if "LowQubit" in Path(file_path).name:
        # all qubits are in a single register, with the target first
        target = 0
        inputs = list(range(1, input_count + 1))
        circuit = QuantumCircuit(allocated)
    else:
        inputs = list(range(input_count))
        target = input_count
        circuit = QuantumCircuit(input_count + 1 + allocated)

    def qubit_index(match):
        if match[0] == "target":
            return target
        offset = input_count + 1 if match[1] == "anc" else 0
        return offset + int(match[2])

    for line in lines:
        match = _QS_GATE.fullmatch(line)
        if match is None:
            if line.strip().endswith(");"):
                raise ValueError(f"unsupported gate: {line.strip()}")
            continue

        is_adjoint, name = match[1] is not None, match[2]
        qubits = [qubit_index(m) for m in _QS_QUBIT.finditer(match[3])]
        if name == "ApplyAnd":
            circuit.ccx(*qubits)
        elif name == "CNOT":
            circuit.cx(*qubits)
        elif is_adjoint and name in ("S", "T"):
            getattr(circuit, name.lower() + "dg")(*qubits)
        else:  # X, Z and H are their own adjoints
            getattr(circuit, name.lower())(*qubits)

    return Oracle(circuit, inputs, target)


# Chain oracles, such that the output of each oracle is the first input of the next one.
# Returns the qubits (inputs + [target]) of each oracle, and the total number of qubits.
def chained_layout(input_counts: list[int]) -> tuple[list[list[int]], int]:
    layout = []
    qubits = 1
    for input_count in input_counts:
        layout.append([qubits - 1 + i for i in range(input_count + 1)])
        qubits += input_count
    return layout, qubits


# the inputs that are not the output of an earlier oracle start in a uniform superposition
def _superposition_qubits(layout: list[list[int]]) -> list[int]:
    return [q for i, qubits in enumerate(layout) for q in qubits[min(i, 1) : -1]]


# the chained benchmark in the qiskit format. The ancillas of all oracles are placed last
def chained_oracles_as_qiskit(oracles: list[Oracle]) -> QuantumCircuit:
    layout, qubits = chained_layout([len(o.inputs) for o in oracles])
    circuit = QuantumCircuit(qubits + sum(len(o.ancillas) for o in oracles))
    circuit.h(_superposition_qubits(layout))

    next_ancilla = qubits
    for oracle, oracle_qubits in zip(oracles, layout):
        placement = dict(zip(oracle.inputs + [oracle.target], oracle_qubits))
        for ancilla in oracle.ancillas:
            placement[ancilla] = next_ancilla
            next_ancilla += 1
        circuit.compose(
            oracle.circuit,
            qubits=[placement[q] for q in range(oracle.circuit.num_qubits)],
            inplace=True,
        )
    return circuit


# the chained benchmark in the internal format, which needs no ancillas
def chained_oracles_internal_format(truth_tables: list[str]) -> tuple[list, int]:
    layout, qubits = chained_layout([int(math.log2(len(t))) for t in truth_tables])
    circuit = [HGate(q) for q in _superposition_qubits(layout)]
    for truth_table, oracle_qubits in zip(truth_tables, layout):
        circuit += C_phi_XGate(oracle_qubits, truth_table)
    return circuit, qubits


# 'variant' is the folder in the benchmark suite, e.g. "low-tcount" or "low-qubits"
def list_oracle_files(variant: str) -> list[Path]:
    files = sorted((STG_BENCHMARKS / "qs-circuits" / variant).glob("Function*.qs"))
    if not files:
        raise FileNotFoundError(
            f"{STG_BENCHMARKS} not found, see README.md for how to download it"
        )
    return files


def file_path_to_truth_table_hex(file_path) -> str:
    return re.search(r"Function([0-9a-f]+)Low", Path(file_path).name)[1]
