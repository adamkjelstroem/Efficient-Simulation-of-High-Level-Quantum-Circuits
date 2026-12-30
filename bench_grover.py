from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate


from run_experiment import (
    run_qiskit_methods_and_store_in_res,
    load_res,
    store_res,
    run_our_method_on_internal_format_and_store_in_res,
)
from simulator import C_phi_XGateSingleTrueEntry, C_phi_XGateCNF
from simulator import HGate, XGate


# The diffusion step is the same for all circuits below: up to global phase, it flips the
# sign of the uniform superposition, using that the target qubit is in the state ket{-}.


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

        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], "0" * fn_bitcnt
        )

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def gen_grover_as_qiskit(fn_bitcnt: int, true_entry: str, repetitions):
    n = fn_bitcnt + 1
    qs = QuantumCircuit(fn_bitcnt + 1)
    qs.x(n - 1)
    qs.h(n - 1)
    for i in range(fn_bitcnt):
        qs.h(i)

    for _ in range(repetitions):
        # NOTE Qiskit puts the control state of the first qubit last
        qs.append(
            MCXGate(fn_bitcnt, ctrl_state=true_entry[::-1]),
            [i for i in range(fn_bitcnt + 1)],
        )

        for i in range(fn_bitcnt):
            qs.h(i)

        qs.append(MCXGate(fn_bitcnt, ctrl_state=0), [i for i in range(fn_bitcnt + 1)])

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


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

        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], "0" * fn_bitcnt
        )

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

        qs.append(
            MCXGate(fn_bitcnt, ctrl_state=0), [i for i in range(fn_bitcnt)] + [target]
        )

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


BENCH_SIZES = [5, 10, 15, 20, 25, 30, 40, 45, 50, 75, 100, 200, 500, 1000]


def run_all_benchmarks_basic():
    for benchmark_size in BENCH_SIZES:
        print("BENCHMARK SIZE: ", benchmark_size)
        repetitions = 5
        true_entry = "1" * (benchmark_size - 1)  # the last qubit is the target

        res_file_path = "results_grover/" + str(benchmark_size) + ".json"
        res = load_res(res_file_path, {"size": benchmark_size})

        res = run_our_method_on_internal_format_and_store_in_res(
            gen_grover_circuit_internal_format(
                benchmark_size - 1,
                true_entry,
                repetitions,
            ),
            benchmark_size,
            res,
        )

        qiskit_circ = gen_grover_as_qiskit(
            benchmark_size - 1, true_entry, repetitions
        )

        res = run_qiskit_methods_and_store_in_res(qiskit_circ, res)

        store_res(res_file_path, res, should_print=True)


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

        res_file_path = "results_grover_cnf/" + str(benchmark_size) + ".json"

        res = load_res(
            res_file_path, {"size": benchmark_size, "repetitions": repetitions}
        )

        instance_internal_format = gen_grover_CNF_circuit_internal_format(
            repetitions, cnf_instance
        )
        res = run_our_method_on_internal_format_and_store_in_res(
            instance_internal_format, benchmark_size + 1, res  # +1 for the target
        )

        qiskit_circ = gen_grover_CNF_circuit_as_qiskit(repetitions, cnf_instance)

        res = run_qiskit_methods_and_store_in_res(qiskit_circ, res)

        store_res(res_file_path, res, should_print=True)


if __name__ == "__main__":
    # run_all_benchmarks_basic()
    run_all_benchmarks_CNF()
