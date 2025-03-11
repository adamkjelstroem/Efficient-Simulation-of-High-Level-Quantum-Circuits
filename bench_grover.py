from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate


from run_experiment import run_raw_circuit_on_qiskit_method
from simulator import C_phi_XGate, CkXGate, C_phi_XGateSingleTrueEntry, C_phi_XGateCNF
from simulator import HGate, XGate
from simulator import simulate
import math
import time
import os
import json


def gen_grover_circuit_internal_format(fn_bitcnt: int, true_entry: str, repetitions):
    n = fn_bitcnt + 1  # 1 target bit
    circuit = []

    # set target bit to ket{-}
    circuit = circuit + [XGate(n - 1), HGate(n - 1)]

    # initial round of H gates
    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    for _ in range(repetitions):
        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], true_entry
        )

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

        circuit = circuit + CkXGate([i for i in range(n)])

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def gen_grover_as_qiskit(fn_bitcnt: int, repetitions):
    n = fn_bitcnt + 1
    qs = QuantumCircuit(fn_bitcnt + 1)
    qs.x(n - 1)
    qs.h(n - 1)
    for i in range(fn_bitcnt):
        qs.h(i)

    for _ in range(repetitions):
        qs.append(MCXGate(fn_bitcnt, ctrl_state=0), [i for i in range(fn_bitcnt + 1)])

        for i in range(fn_bitcnt):
            qs.h(i)

        qs.append(MCXGate(fn_bitcnt), [i for i in range(fn_bitcnt + 1)])

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


CNF_instance = ["0100001001", "0110110101", "000101010"]


def gen_grover_CNF_circuit_internal_format(repetitions, CNF_instance: list[str]):

    n = sum([len(x) for x in CNF_instance]) + 1
    fn_bitcnt = n - 1
    circuit = []

    circuit = circuit + [XGate(n - 1), HGate(n - 1)]

    # initial round of H gates
    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    for _ in range(repetitions):
        circuit = circuit + C_phi_XGateCNF([i for i in range(n)], CNF_instance)

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

        circuit = circuit + CkXGate([i for i in range(n)])

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def gen_grover_CNF_circuit_as_qiskit(repetitions, CNF_instance: list[str]):
    ancillas = len(CNF_instance) + 1
    fn_bitcnt = sum([len(x) for x in CNF_instance])
    n = fn_bitcnt + ancillas

    ancilla_idx = fn_bitcnt

    target = n - 1  # the target qubit

    qs = QuantumCircuit(n)
    qs.x(target)  # initialize target using |0> -X-> -H-> |->
    qs.h(target)
    for i in range(fn_bitcnt):
        qs.h(i)

    for _ in range(repetitions):
        offset = 0
        for i, el in enumerate(CNF_instance):
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)
            qs.mcx([offset + j for j in range(len(el))], ancilla_idx + i)
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)

            qs.x(ancilla_idx + i)

            offset += len(el)

        # then use C^k X to combine them
        qs.mcx([ancilla_idx + j for j in range(len(CNF_instance))], target)

        # then uncompute
        offset = 0
        for i, el in enumerate(CNF_instance):
            qs.x(ancilla_idx + i)

            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)
            qs.mcx([offset + j for j in range(len(el))], ancilla_idx + i)
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)

            offset += len(el)

        for i in range(fn_bitcnt):
            qs.h(i)

        qs.mcx([i for i in range(fn_bitcnt)], target)

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


def timer(func):
    t1 = time.time()
    res = func()
    t2 = time.time()
    return t2 - t1, res


BENCH_SIZES = [5, 10, 15, 20, 25, 30, 40, 45, 50, 75, 100, 200, 500, 1000]


def run_all_benchmarks_basic():
    for benchmark_size in BENCH_SIZES:
        print("BENCHMARK SIZE: ", benchmark_size)
        repetitions = 5

        res = None
        res_file_path = "results_grover/" + str(benchmark_size) + ".json"
        if not os.path.isfile(res_file_path):
            res = {"size": benchmark_size}
        else:
            with open(res_file_path) as f:
                res = json.load(f)

        (our_time_s, _) = timer(
            lambda: simulate(
                gen_grover_circuit_internal_format(
                    benchmark_size - 1,
                    "1" * benchmark_size,
                    repetitions,
                ),
                "0" * benchmark_size,
            )
        )
        if "our_time_s" not in res:
            res["our_time_s"] = our_time_s

        qiskit_circ = gen_grover_as_qiskit(benchmark_size - 1, repetitions)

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


# Run all CNF-type benchmarks
def run_all_benchmarks_CNF():

    # the pattern is "01010101..."
    def pattern(len):
        return ("01" * len)[:len]

    def cnf_ins(benchmark_size):
        p1 = pattern(benchmark_size // 3)
        p2 = pattern(benchmark_size // 3)
        p3 = pattern(benchmark_size - len(p1) - len(p2))
        return [p1, p2, p3]

    repetitions = 3

    for benchmark_size in BENCH_SIZES:
        print("BENCHMARK SIZE: ", benchmark_size)

        # generate CNF instance:
        cnf_instance = cnf_ins(benchmark_size)

        # generate results

        res = None
        res_file_path = "results_grover_cnf/" + str(benchmark_size) + ".json"
        if not os.path.isfile(res_file_path):
            res = {"size": benchmark_size, "repetitions": repetitions}
        else:
            with open(res_file_path) as f:
                res = json.load(f)

        if "our_time_s" not in res:
            instance_internal_format = gen_grover_CNF_circuit_internal_format(
                repetitions, cnf_instance
            )

            print("internal format gate count:", len(instance_internal_format))

            (our_time_s, _) = timer(
                lambda: simulate(
                    instance_internal_format,
                    "0" * benchmark_size,
                )
            )
            res["our_time_s"] = our_time_s

        qiskit_circ = gen_grover_CNF_circuit_as_qiskit(repetitions, cnf_instance)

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


# run_all_benchmarks_basic()
run_all_benchmarks_CNF()
