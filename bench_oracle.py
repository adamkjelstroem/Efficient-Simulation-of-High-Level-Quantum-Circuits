# TODO take inspiration from gen_CVO_QRAM_benchmarks.py for this


from qiskit import QuantumCircuit
from run_experiment import run_raw_circuit_on_qiskit_method
from simulator import C_phi_RzGate
from simulator import HGate
from simulator import simulate
import math
import time
import os
import json


# generate circuits of the form H^{otimes 5} C_\varphi X H^{otimes 5}
# for different choices of varphi: {0,1}^5 \arrow {0,1}


# fn_bitcount: number of bits in the input domain
# truth_table_string: truth table encoded as a bit-string
def gen_circuit_internal_format(fn_bitcnt: int, truth_table_string: str):
    n = fn_bitcnt + 1  # 1 target bit
    circuit = []

    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]
    circuit.append(C_phi_RzGate([i for i in range(n)], math.pi, truth_table_string))
    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def timer(func):
    t1 = time.time()
    res = func()
    t2 = time.time()
    return t2 - t1, res


def parse_dot_qs_file_to_qiskit(file_path):
    qs = None

    with open(file_path) as f:
        lines = f.readlines()

        ancillas = 0
        qubits = 7  # fixed for these circuits

        # parse for number of ancillas
        for line in lines:
            if "using" in line:
                ancillas = int(line.split("[")[1].split("]")[0])

        qs = QuantumCircuit(qubits + ancillas)

        # parse lines
        for line in lines:
            is_CCX = "ApplyAnd" in line
            is_CX = "CNOT" in line
            is_X = "X" in line

            if is_CCX or is_CX or is_X:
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
    return qs


def run_all_benchmarks():
    # run all benchmarks in the 'stg_benchmarks/qs-circuits/low-tcount' folder.
    folder_path = "stg_benchmarks/qs-circuits/low-tcount"
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if not filename.endswith(".qs"):
            continue
        if not os.path.isfile(file_path):  # Only process files, skip directories
            continue

        fn_truth_table_hex = filename.split("Function")[1].split("LowTCount")[0]
        fn_truth_table_int = int(fn_truth_table_hex, 16)
        fn_truth_table_string = bin(fn_truth_table_int)[2:]
        print(fn_truth_table_string)

        res = None
        res_file_path = "results_oracle/" + str(fn_truth_table_hex) + ".json"
        if not os.path.isfile(res_file_path):
            res = {"truth_table_hex": fn_truth_table_hex}
        else:
            with open(res_file_path) as f:
                res = json.load(f)

        (our_time_s, _) = timer(
            lambda: simulate(
                gen_circuit_internal_format(5, fn_truth_table_string), "0" * 6
            )
        )
        if "our_time_s" not in res:
            res["our_time_s"] = our_time_s

        qiskit_circ = parse_dot_qs_file_to_qiskit(file_path)

        methods = [
            "matrix_product_state",
            "statevector",
            "density_matrix",
            "extended_stabilizer",
            # "tensor_network", # TODO can only run if we enable GPU
        ]

        for method in methods:
            method_key = "time_" + method + "_s"
            if method_key in res:
                continue

            res[method_key] = run_raw_circuit_on_qiskit_method(qiskit_circ, method)

        to_write = json.dumps(res, indent=4)
        print("writing result:")
        print(to_write)

        try:
            with open(res_file_path, "w") as file:
                file.write(to_write)
        except FileExistsError:
            continue  # do nothing


run_all_benchmarks()

if False:
    # truth tables:
    all_0 = "00000000000000000000000000000000"  # f(x)=false
    some_pattern = "00001000001111001110011000010010"

    circuit = gen_circuit_internal_format(5, some_pattern)

    (t, _) = timer(lambda: simulate(circuit, "0" * 6))

    print(t, "s")

    # TODO get circuits from
    # https://github.com/gmeuli/stg-benchmark
    # TODO remember to cite their paper as src
