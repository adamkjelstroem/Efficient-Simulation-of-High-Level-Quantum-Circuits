from qiskit import QuantumCircuit
from run_experiment import (
    run_qiskit_methods_and_store_in_res,
    load_res,
    store_res,
    run_our_method_on_internal_format_and_store_in_res,
)
from simulator import C_phi_RzGate, CkXGate
from simulator import HGate
import math
import os
import random


# generate circuits of the form H^{otimes 5} C_\varphi X
# for different choices of varphi: {0,1}^5 \arrow {0,1}


# fn_bitcount: number of bits in the input domain
# truth_table_string: truth table encoded as a bit-string
def gen_circuit_internal_format(fn_bitcnt: int, truth_table_string: str):
    n = fn_bitcnt + 1  # 1 target bit
    circuit = []

    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]
    circuit.append(C_phi_RzGate([i for i in range(n)], math.pi, truth_table_string))
    # circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


# Parse files from the /stg_benchmarks folder
# in the .qs file format into the qiskit format
def parse_dot_qs_file_to_qiskit(file_path):
    qs = None

    with open(file_path) as f:
        lines = f.readlines()

        ancillas = 0
        qubits = 6  # fixed for these circuits (5 inputs, 1 output)

        # parse for number of ancillas
        for line in lines:
            if "using" in line:
                ancillas = int(line.split("[")[1].split("]")[0])

            if "LowQubit():" in line:  # handles the "low-qubit" benchmarks
                qubits = 0

        qs = QuantumCircuit(qubits + ancillas)

        # parse lines
        for line in lines:
            is_CCX = "ApplyAnd" in line
            is_CX = "CNOT" in line
            is_X = "X" in line

            is_adjoint = "Adjoint " in line
            is_T = "T " in line
            is_S = "S " in line
            is_H = "H " in line

            is_gate = is_CCX or is_CX or is_X or is_T or is_S or is_H

            if is_gate:
                # parse a gate
                params_parsed = []
                params_string = line.split("(")[1].split(")")[0]
                for param in params_string.split(","):
                    if "target" in param:
                        qubit_index = qubits - 1
                    else:
                        qubit_index = int(param.split("[")[1].split("]")[0])
                    is_ancilla = "anc" in param
                    params_parsed.append(qubit_index + (qubits if is_ancilla else 0))

                if is_CCX:
                    qs.ccx(params_parsed[0], params_parsed[1], params_parsed[2])
                if is_CX:
                    qs.cx(params_parsed[0], params_parsed[1])
                if is_X:
                    qs.x(params_parsed[0])
                if is_T:
                    qs.t(params_parsed[0])
                    if is_adjoint:
                        qs.s(params_parsed[0])
                        qs.s(params_parsed[0])
                        qs.s(params_parsed[0])
                if is_S:
                    qs.s(params_parsed[0])
                    if is_adjoint:
                        qs.s(params_parsed[0])
                        qs.s(params_parsed[0])
                if is_H:
                    qs.h(params_parsed[0])
    return qs


def compose_several_qiskit_circuits_chained(circuits: list[QuantumCircuit]):
    total_qubits = sum(c.num_qubits for c in circuits) + 1 - len(circuits)

    combined_circuit = QuantumCircuit(total_qubits)

    # Apply H to input qubits
    offset = 0
    for j, circuit in enumerate(circuits):
        # apply H to the first 5 qubits
        for i in range(5):
            if j != 0 and i == 0:
                # only the first gets 5, all others get 4 (the last one is wired as an input from the previous one)
                continue
            combined_circuit.h(i + offset)

        offset += circuit.num_qubits - 1

    # insert the circuits
    offset = 0
    for circuit in circuits:
        new_qubits = [offset + i for i in range(circuit.num_qubits)]
        combined_circuit.compose(
            circuit,
            qubits=new_qubits,
            inplace=True,
        )

        offset += circuit.num_qubits - 1

    return combined_circuit


def compose_several_qiskit_circuits(circuits: list[QuantumCircuit]):
    total_qubits = sum(c.num_qubits for c in circuits) + 1
    # NOTE the +1 is for the output bit of the composition

    combined_circuit = QuantumCircuit(total_qubits)

    # Apply H to input qubits
    offset = 0
    for circuit in circuits:
        # apply H to the first 5 qubits
        for i in range(5):
            combined_circuit.h(i + offset)

        offset += circuit.num_qubits

    # insert the circuits
    offset = 0
    for circuit in circuits:
        new_qubits = [offset + i for i in range(circuit.num_qubits)]
        combined_circuit.compose(
            circuit,
            qubits=new_qubits,
            inplace=True,
        )

        offset += circuit.num_qubits

    offset = 0
    target_qubits = []
    for circuit in circuits:

        # NOTE this line works for the "low-qubits" benchmarks
        target_qubits.append(circuit.num_qubits + offset - 1)

        # TODO this line works for the "low-tcount" benchmarks
        # target_qubits.append(offset + 5)  # the target qubit is the 6th (+5)
        offset += circuit.num_qubits

    combined_circuit.mcx(target_qubits, combined_circuit.num_qubits - 1)

    return combined_circuit


def list_all_benchmark_file_paths_low_tcount() -> list[str]:
    return list_all_benchmarks_in_folder("stg_benchmarks/qs-circuits/low-tcount")


def list_all_benchmark_file_paths_low_qubits() -> list[str]:
    return list_all_benchmarks_in_folder("stg_benchmarks/qs-circuits/low-qubits")


def list_all_benchmarks_in_folder(folder_path: str) -> list[str]:
    res = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if not filename.endswith(".qs"):
            continue
        if not os.path.isfile(file_path):  # Only process files, skip directories
            continue
        res.append(file_path)
    return sorted(res)


def run_combined_benchmarks():
    all_benchmark_file_paths = list_all_benchmark_file_paths_low_qubits()

    for number_of_benchmarks_to_combine in range(1, 20):
        random.seed(
            number_of_benchmarks_to_combine
        )  # fixed seed as a function of number_of_benchmarks_to_combine

        selected_file_paths = random.sample(
            all_benchmark_file_paths, number_of_benchmarks_to_combine
        )

        selected_circuits = [
            parse_dot_qs_file_to_qiskit(file_path) for file_path in selected_file_paths
        ]

        selected_benchmarks_truth_table_bin = [
            file_path_to_truth_table_bin_and_hex_string(c)[0]
            for c in selected_file_paths
        ]

        # TODO we're running a test of this
        composed_circuit = compose_several_qiskit_circuits_chained(selected_circuits)

        result_path = (
            "results_oracle_combined/" + str(number_of_benchmarks_to_combine) + ".json"
        )
        res = load_res(
            result_path,
            {
                "selected_benchmarks_truth_table_bin": selected_benchmarks_truth_table_bin,
                "num_oracles": number_of_benchmarks_to_combine,
            },
        )

        print("results so far:", res)

        res = run_qiskit_methods_and_store_in_res(composed_circuit, res)

        internal_format, internal_qubit_count = combined_benchmark_internal_format(
            selected_benchmarks_truth_table_bin
        )

        store_res(result_path, res, should_print=True)

        res = run_our_method_on_internal_format_and_store_in_res(
            internal_format, internal_qubit_count, res
        )

        store_res(result_path, res, should_print=True)


# produce the combined benchmark.
def combined_benchmark_internal_format(
    selected_benchmarks_truth_table_bin: list[str],
) -> tuple[list, int]:
    QUBITS_PER_ORIG_BENCH = 6
    # need 5 qubits per original benchmark: 5 for the inputs, 1 for the intermediate output

    # + 1 for the combined output
    qubits = len(selected_benchmarks_truth_table_bin) * QUBITS_PER_ORIG_BENCH + 1

    all_ancillary_qubits = [
        6 * i + 6 for i in range(len(selected_benchmarks_truth_table_bin))
    ]

    circuit = []
    circuit = circuit + [
        HGate(i) for i in range(qubits - 1) if not i in all_ancillary_qubits
    ]  # apply H to all input qubits, skipping all ancillary qubits

    offset = 0
    for truth_table_bin in selected_benchmarks_truth_table_bin:
        circuit.append(HGate(offset + 6))
        circuit.append(
            C_phi_RzGate(
                [offset + i for i in range(QUBITS_PER_ORIG_BENCH)],
                math.pi,
                truth_table_bin,
            )
        )
        circuit.append(HGate(offset + 6))

        offset += QUBITS_PER_ORIG_BENCH

    circuit = circuit + CkXGate(all_ancillary_qubits)

    return circuit, qubits


def file_path_to_truth_table_bin_and_hex_string(file_path: str) -> tuple[str, str]:
    filename = file_path.split("/")[-1]
    fn_truth_table_hex = (
        filename.split("Function")[1].split("LowTCount")[0].split("LowQubit")[0]
    )
    fn_truth_table_int = int(fn_truth_table_hex, 16)
    fn_truth_table_bin = bin(fn_truth_table_int)[2:]
    return fn_truth_table_bin, fn_truth_table_hex


def run_all_benchmarks():
    for file_path in list_all_benchmark_file_paths_low_tcount():
        fn_truth_table_bin, fn_truth_table_hex = (
            file_path_to_truth_table_bin_and_hex_string(file_path)
        )
        print(fn_truth_table_bin)

        res_file_path = "results_oracle/" + str(fn_truth_table_hex) + ".json"

        res = load_res(
            res_file_path,
            {
                "truth_table_hex": fn_truth_table_hex,
                "truth_table_bin": fn_truth_table_bin,
            },
        )

        res = run_our_method_on_internal_format_and_store_in_res(
            gen_circuit_internal_format(5, fn_truth_table_bin), 6, res
        )

        qiskit_circ = parse_dot_qs_file_to_qiskit(file_path)

        res = run_qiskit_methods_and_store_in_res(qiskit_circ, res)

        store_res(res_file_path, res, should_print=True)


# run_all_benchmarks()
run_combined_benchmarks()
