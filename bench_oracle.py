# TODO take inspiration from gen_CVO_QRAM_benchmarks.py for this


from qiskit import QuantumCircuit
from simulator import C_phi_RzGate
from simulator import HGate
from simulator import simulate
import math
import time
import os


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

        qiskit_circ = parse_dot_qs_file_to_qiskit(file_path)

        # TODO perform simulation on different benchmarks as before
        # TODO reuse code

        fn_truth_table_hex = filename.split("Function")[1].split("LowTCount")[0]
        fn_truth_table_int = int(fn_truth_table_hex, 16)
        print(bin(fn_truth_table_int))

    pass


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
