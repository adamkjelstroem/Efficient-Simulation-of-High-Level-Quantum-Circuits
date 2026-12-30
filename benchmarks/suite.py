"""The benchmark instances. Each function runs one benchmark and stores its results."""

import random
from pathlib import Path

from benchmarks import comparator, cvo_qram, grover, oracles
from benchmarks.runner import (
    OURS,
    OURS_TRANSPILED,
    QISKIT_METHODS,
    run_instance,
    run_ours,
    run_ours_transpiled,
    run_qiskit,
)
from hlqsim import from_qiskit

RESULTS = Path(__file__).resolve().parent.parent / "results"

GROVER_SIZES = [5, 10, 15, 20, 25, 30, 40, 45, 50, 75, 100, 200, 500, 1000]


def _qiskit_runs(circuit) -> dict:
    return {
        method: lambda timeout, method=method: run_qiskit(circuit, method, timeout)
        for method in QISKIT_METHODS
    }


def run_cvo_qram(timeout: float, max_size: int):
    for entries in [1, 2, 3, 4]:
        timed_out = set()
        for bits in [5, 10, 20, 50, 100, 200, 500, 1000]:
            if bits > max_size:
                break
            random.seed(f"{bits}-{entries}")  # the same data in every run
            circuit = cvo_qram.cvoqram(cvo_qram.generate_dictionary(bits, entries))
            internal, qubits = from_qiskit(circuit)
            run_instance(
                RESULTS / "cvo_qram" / f"bits-{bits}_entries-{entries}.json",
                {"bits": bits, "entries": entries},
                {
                    OURS: lambda t: run_ours(internal, qubits, t),
                    OURS_TRANSPILED: lambda t: run_ours_transpiled(circuit, t),
                    **_qiskit_runs(circuit),
                },
                timeout,
                timed_out,
            )


def run_comparator(timeout: float, max_size: int):
    timed_out = set()
    for size in range(1, min(19, max_size) + 1):
        circuit = comparator.gen_circuit(size)
        internal, qubits = from_qiskit(circuit)
        direct = comparator.gen_circuit_high_level(size)
        run_instance(
            RESULTS / "comparator" / f"size-{size}.json",
            {"size": size},
            {
                "ours_direct": lambda t: run_ours(direct, 2 * size + 1, t),
                OURS: lambda t: run_ours(internal, qubits, t),
                OURS_TRANSPILED: lambda t: run_ours_transpiled(circuit, t),
                **_qiskit_runs(circuit),
            },
            timeout,
            timed_out,
        )


def run_oracles(timeout: float, max_size: int):
    for path in oracles.list_oracle_files("low-tcount"):
        oracle = oracles.parse_dot_qs_file(path)
        truth_table = oracle.truth_table()
        name = oracles.file_path_to_truth_table_hex(path)
        internal, qubits = oracles.chained_oracles_internal_format([truth_table])
        run_instance(
            RESULTS / "oracles" / f"{name}.json",
            {"truth_table_hex": name, "truth_table": truth_table},
            {
                OURS: lambda t: run_ours(internal, qubits, t),
                **_qiskit_runs(oracles.chained_oracles_as_qiskit([oracle])),
            },
            timeout,
            set(),  # the instances are not ordered by size
        )


def run_oracles_chained(timeout: float, max_size: int):
    files = oracles.list_oracle_files("low-qubits")
    timed_out = set()
    for count in range(1, min(19, max_size) + 1):
        random.seed(count)  # the same oracles in every run
        selected = [oracles.parse_dot_qs_file(f) for f in random.sample(files, count)]
        truth_tables = [oracle.truth_table() for oracle in selected]
        internal, qubits = oracles.chained_oracles_internal_format(truth_tables)
        run_instance(
            RESULTS / "oracles_chained" / f"oracles-{count}.json",
            {"oracles": count, "truth_tables": truth_tables},
            {
                OURS: lambda t: run_ours(internal, qubits, t),
                **_qiskit_runs(oracles.chained_oracles_as_qiskit(selected)),
            },
            timeout,
            timed_out,
        )


def run_grover(timeout: float, max_size: int):
    iterations = 5
    timed_out = set()
    for qubits in GROVER_SIZES:
        if qubits > max_size:
            break
        entry = "1" * (qubits - 1)  # the last qubit is the target
        internal = grover.gen_grover_circuit_internal_format(
            qubits - 1, entry, iterations
        )
        circuit = grover.gen_grover_as_qiskit(qubits - 1, entry, iterations)
        run_instance(
            RESULTS / "grover" / f"qubits-{qubits}.json",
            {"qubits": qubits, "iterations": iterations},
            {OURS: lambda t: run_ours(internal, qubits, t), **_qiskit_runs(circuit)},
            timeout,
            timed_out,
        )


def run_grover_cnf(timeout: float, max_size: int):
    iterations = 3
    timed_out = set()
    for variables in GROVER_SIZES:
        if variables > max_size:
            break
        formula = grover.cnf_instance(variables)
        internal = grover.gen_grover_CNF_circuit_internal_format(iterations, formula)
        circuit = grover.gen_grover_CNF_circuit_as_qiskit(iterations, formula)
        run_instance(
            RESULTS / "grover_cnf" / f"variables-{variables}.json",
            {"variables": variables, "iterations": iterations},
            {
                OURS: lambda t: run_ours(internal, variables + 1, t),
                **_qiskit_runs(circuit),
            },
            timeout,
            timed_out,
        )


BENCHMARKS = {
    "cvo_qram": run_cvo_qram,
    "comparator": run_comparator,
    "oracles": run_oracles,
    "oracles_chained": run_oracles_chained,
    "grover": run_grover,
    "grover_cnf": run_grover_cnf,
}
