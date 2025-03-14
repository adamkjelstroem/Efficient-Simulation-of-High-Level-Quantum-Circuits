from qiskit import QuantumCircuit, transpile
import os
import simulator
import time
import json
from qiskit_aer import AerSimulator
import datetime
from gen_comparator_benchmarks import gen_circuit as generate_comparator_circuit

MAX_MEMORY_MB = 10000  # 10 GB
# NOTE we have 16 GB on this computer, so this is ok
MAX_QUBITS = 1001  # matches biggest benchmark we have, plus a small 'off-by-one' margin

TIMEOUT_FOR_OUR_TOOL = 60 * 60  # NOTE 1 hr


QISKIT_METHODS_FOR_COMPARISON = [
    "matrix_product_state",
    "statevector",
    "density_matrix",
    "extended_stabilizer",
    # "tensor_network", # TODO can only run if we enable GPU
]

KEY_TIME_OUR_TOOL_SECONDS = "time_our_tool_s"
KEY_TIME_OUR_TOOL_TRANSPILED_SECONDS = "time_our_tool_transpiled_s"


# returns time in seconds
def timer(func):
    t1 = time.time()
    res = func()
    t2 = time.time()
    return t2 - t1, res


def load_res(res_path: str, default: dict) -> dict:
    if os.path.exists(res_path):
        with open(res_path) as f:
            data = json.load(f)
            for k in default:
                if k not in data:
                    data[k] = default[k]
            return data
    return default


def store_res(res_path: str, res: dict, should_print=False):
    try:
        with open(res_path, "w") as file:
            to_write = json.dumps(res, indent=4)
            if should_print:
                print("writing result")
                print(to_write)
            file.write(to_write)
    except FileExistsError:
        print("file exists error on write to", res_path)


def timer_for_our_tool_internal_format(internal_format: list, qubits: int):
    our_tool_s, simulation_result = timer(
        lambda: simulator.simulate(
            internal_format, [0] * qubits, timeout=TIMEOUT_FOR_OUR_TOOL
        )
    )
    if simulation_result == simulator.RES_ERR:
        # NOTE TIMEOUT
        print("TIMEOUT")
        return "TO"
    else:
        print("time taken (s):", our_tool_s)
        return our_tool_s


def timer_for_our_tool(circuit: QuantumCircuit):
    internal_format, n = simulator.from_qiskit(circuit)
    return timer_for_our_tool_internal_format(internal_format, n)


def transpile_using_aer_method(method: str, raw_circuit: QuantumCircuit):
    aer_sim = AerSimulator(method=method, max_memory_mb=MAX_MEMORY_MB)

    aer_sim.set_max_qubits(MAX_QUBITS)

    return transpile(raw_circuit, aer_sim)


def run_raw_circuit_on_qiskit_method(raw_circuit: QuantumCircuit, qiskit_method: str):
    print("transpiling for method:", qiskit_method)
    aer_sim = AerSimulator(method=qiskit_method, max_memory_mb=MAX_MEMORY_MB)

    # NOTE High enough that this should not be a problem
    aer_sim.set_max_qubits(1002)  # 1000 matches the biggest benchmark we have
    # NOTE setting it to 1002 avoids a silly mistake where we have an extra bit...
    # TODO should really be fixed in a different way
    # TODO the issue is that we need n=k+1 qubits because the C^k Rz gate operates over k+1 bits

    try:
        transpiled_for_aer = transpile(raw_circuit, aer_sim)
    except Exception as e:
        return str(e)

    # NOTE we need this for the weak simulator to compute any entries
    # except in the methods "unitary" and "superop" which do not support measurements
    if not (qiskit_method in ["unitary", "superop"]):
        transpiled_for_aer.measure_all()

    print("running theirs", datetime.datetime.now())

    def run_theirs():
        aer_job = aer_sim.run(transpiled_for_aer, shots=1)
        result = aer_job.result()
        as_dict = result.to_dict()
        if not as_dict["success"]:
            # an error occurred
            error_msg = as_dict["status"]
            if "memory" in error_msg:
                return "OOM"
            return error_msg
        return None

    time_theirs_s, err = timer(run_theirs)
    if err is not None:
        return err
    else:
        print("time taken (s):", time_theirs_s)
        return time_theirs_s


def run_our_method_on_raw_circuit(raw_circuit: QuantumCircuit, res: dict) -> dict:
    # run our tool directly
    if KEY_TIME_OUR_TOOL_SECONDS not in res:
        print("running our tool", datetime.datetime.now())
        res[KEY_TIME_OUR_TOOL_SECONDS] = timer_for_our_tool(raw_circuit)

    # compile using Qiskit (method="extended_stabilizer"), then run our tool
    if KEY_TIME_OUR_TOOL_TRANSPILED_SECONDS not in res:
        print("transpiling for method: time_our_tool_transpiled_s")
        transpiled = transpile_using_aer_method("extended_stabilizer", raw_circuit)

        non_stabilizer_count = transpiled.count_ops().get("rz", 0)

        if non_stabilizer_count > 50:
            res[KEY_TIME_OUR_TOOL_TRANSPILED_SECONDS] = "TO"
        else:
            print(transpiled.count_ops())
            res[KEY_TIME_OUR_TOOL_TRANSPILED_SECONDS] = timer_for_our_tool(transpiled)

    return run_qiskit_methods_and_store_in_res(raw_circuit, res)


def run_qiskit_methods_and_store_in_res(
    raw_circuit: QuantumCircuit, res: dict, methods=QISKIT_METHODS_FOR_COMPARISON
):
    for method in methods:
        method_key = "time_" + method + "_s"
        if method_key in res:
            continue

        res[method_key] = run_raw_circuit_on_qiskit_method(raw_circuit, method)
    return res


def run_our_method_on_internal_format_and_store_in_res(
    circuit_internal_format: list, qubits: int, res: dict
) -> dict:
    if KEY_TIME_OUR_TOOL_SECONDS not in res:
        timing_result = timer_for_our_tool_internal_format(
            circuit_internal_format, qubits
        )
        res[KEY_TIME_OUR_TOOL_SECONDS] = timing_result
    return res


# run all benchmarks in 'folder_path'
def run_benchmarks_qasm_format(folder_path):
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path):  # Only process files, skip directories
            continue
        if not filename.endswith(".qasm"):  # Only process .qasm files
            continue
        if filename == ".DS_Store":
            continue

        result_file_path = os.path.join("results", filename + ".json")

        # unpack and extract info
        [qubits, control_bits_without_target_bit, rotated_entries] = [
            int(x.split("-")[1]) for x in filename.split(".")[0].split("_")
        ]

        # if qubits > 202:
        #    continue  # skip these for now

        res = load_res(
            result_file_path,
            {
                "name": filename,
                "qubits": qubits,
                "control_bits_without_target_bit": control_bits_without_target_bit,
                "ckrz_gates": rotated_entries * 3,
            },
        )

        print("results so far:")
        print(json.dumps(res, indent=4))

        res = run_our_method_on_raw_circuit(
            QuantumCircuit.from_qasm_file(file_path), res
        )

        store_res(result_file_path, res, should_print=True)


def benchmarks_comparator():
    results_folder = "results_comparator"
    for size in range(1, 20):
        filename = f"size-{size}.json"
        result_file_path = os.path.join(results_folder, filename)

        res = load_res(result_file_path, {"size": size, "qubits": size * 3 + 1})

        print("result so far:")
        print(json.dumps(res, indent=4))

        key_high_level = "high_level_s"

        if key_high_level not in res:
            from gen_comparator_benchmarks import comparator_circuit_high_level

            timing_result = timer_for_our_tool_internal_format(
                comparator_circuit_high_level(
                    [i for i in range(size)], [i + size for i in range(size)], size * 2
                ),
                size * 2 + 1,
            )
            res[key_high_level] = timing_result

        # generate benchmark
        circuit = generate_comparator_circuit(size)

        # run benchmark
        res = run_our_method_on_raw_circuit(circuit, res)

        store_res(result_file_path, res, should_print=True)


if __name__ == "__main__":
    # run_benchmarks_qasm_format("benchmarks_CVO_QRAM")
    benchmarks_comparator()
