"""Times our simulator and the simulators of Qiskit Aer with a common time limit."""

import json
import multiprocessing
import signal
import subprocess
import time
from pathlib import Path

from hlqsim import circuit_rank, from_qiskit, simulate

QISKIT_METHODS = [
    "matrix_product_state",
    "statevector",
    "density_matrix",
    "extended_stabilizer",
]
OURS = "ours"
OURS_TRANSPILED = "ours_transpiled"

TIMEOUT = "TO"
OUT_OF_MEMORY = "OOM"
UNSUPPORTED = "ERR"

MAX_MEMORY_MB = 10000

# Qiskit Aer refuses to run circuits whose estimated memory exceeds a limit. For these
# methods, the estimate is a worst case that can be off by many orders of magnitude, so we
# disable it and limit the memory that is actually used instead.
METHODS_WITH_INEXACT_MEMORY_ESTIMATE = ["matrix_product_state", "extended_stabilizer"]
MAX_QUBITS = 5000  # Qiskit Aer requires a limit; this exceeds all benchmarks

# circuits with a higher rank are not attempted, as they are far from finishing within
# any reasonable time limit
MAX_CIRCUIT_RANK = 10**10

# Qiskit Aer lists "rz" as supported by this method, but fails with "invalid parameters"
EXTENDED_STABILIZER_GATES = "ccx ccz cx cz h p s sdg swap sx sxdg t tdg x y z".split()


# Computes a single amplitude of a circuit in the internal format
def _run_ours(circuit, qubits: int) -> tuple:
    start = time.perf_counter()
    simulate(circuit, [0] * qubits)
    return "ok", time.perf_counter() - start


# Samples a single measurement outcome. The time for transpiling is not included.
def _run_qiskit(circuit, method: str) -> tuple:
    from qiskit import transpile

    simulator = _aer_simulator(method)
    if method == "extended_stabilizer":
        circuit = transpile(circuit, basis_gates=EXTENDED_STABILIZER_GATES)
    else:
        circuit = transpile(circuit, simulator)
    circuit.measure_all()

    start = time.perf_counter()
    result = simulator.run(circuit, shots=1).result()
    seconds = time.perf_counter() - start
    if result.success:
        if sum(result.get_counts().values()) != 1:
            return UNSUPPORTED, "no outcome was sampled"
        return "ok", seconds
    status = f"{result.status} {[r.status for r in result.results]}"
    is_memory = "memory" in status.lower() or "bad_alloc" in status
    return (OUT_OF_MEMORY if is_memory else UNSUPPORTED), status


def _aer_simulator(method: str):
    from qiskit_aer import AerSimulator

    is_inexact = method in METHODS_WITH_INEXACT_MEMORY_ESTIMATE
    max_memory_mb = 2**62 // 2**20 if is_inexact else MAX_MEMORY_MB
    # NOTE without max_parallel_shots, the number of shots that fit in a large memory limit
    # overflows, and Qiskit Aer reports success without running any
    simulator = AerSimulator(
        method=method, max_memory_mb=max_memory_mb, max_parallel_shots=1
    )
    simulator.set_max_qubits(MAX_QUBITS)
    return simulator


# Transpiles to the gates of the extended stabilizer method, then runs our simulator
def _run_ours_transpiled(circuit) -> tuple:
    from qiskit import transpile

    transpiled, qubits = from_qiskit(
        transpile(circuit, basis_gates=["cx", "h", "s", "sdg", "x", "rz"])
    )
    if circuit_rank(transpiled) > MAX_CIRCUIT_RANK:
        return TIMEOUT, "circuit rank"
    return _run_ours(transpiled, qubits)


def _child(connection, function, args):
    try:
        connection.send(function(*args))
    except MemoryError:
        connection.send((OUT_OF_MEMORY, "MemoryError"))
    except Exception as e:
        message = f"{type(e).__name__}: {e}"
        is_memory = "memory" in message.lower()
        connection.send((OUT_OF_MEMORY if is_memory else UNSUPPORTED, message))


def _memory_mb(pid: int) -> float:
    output = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
    ).stdout
    return int(output or 0) / 1024


# Runs a function in a separate process, which is stopped if it exceeds the time limit or
# the memory limit. The memory usage is checked ten times per second.
# The limit also covers starting the process and transpiling, the reported time does not.
def run_with_timeout(function, args: tuple, timeout: float):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, function, args))
    process.start()
    sender.close()
    try:
        deadline = time.monotonic() + timeout
        while not receiver.poll(min(0.1, max(0, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                return TIMEOUT
            if _memory_mb(process.pid) > MAX_MEMORY_MB:
                return OUT_OF_MEMORY
        status, value = receiver.recv()
    except EOFError:  # the process was killed
        process.join()
        # the operating system kills processes when it runs out of memory
        is_memory = process.exitcode == -signal.SIGKILL
        status = OUT_OF_MEMORY if is_memory else UNSUPPORTED
        value = f"the process ended with exit code {process.exitcode}"
    finally:
        process.kill()
        process.join()

    if status == "ok":
        return value
    print(f"    {status}: {value}")
    return status


def run_ours(circuit: list, qubits: int, timeout: float):
    if circuit_rank(circuit) > MAX_CIRCUIT_RANK:
        return TIMEOUT
    return run_with_timeout(_run_ours, (circuit, qubits), timeout)


def run_ours_transpiled(circuit, timeout: float):
    return run_with_timeout(_run_ours_transpiled, (circuit,), timeout)


def run_qiskit(circuit, method: str, timeout: float):
    return run_with_timeout(_run_qiskit, (circuit, method), timeout)


# Runs all methods on one instance and stores the results in a JSON file. Methods with a
# stored result are skipped, so an interrupted run can be continued.
# 'runs' maps the name of each method to a function that takes the time limit.
# 'timed_out' has the methods that reached the time limit on a smaller instance of the
# same series. These are not run, and are marked as timeouts.
def run_instance(
    path: Path, info: dict, runs: dict, timeout: float, timed_out: set
) -> None:
    result = {**info, "timeout_s": timeout, "times_s": {}, "not_run": []}
    if path.exists():
        result = json.loads(path.read_text())
        if any(result.get(key) != value for key, value in info.items()):
            raise ValueError(f"{path} is for another instance, delete it to continue")
        if result["timeout_s"] != timeout:
            raise ValueError(f"{path} has another time limit, delete it to continue")

    for method, run in runs.items():
        if method not in result["times_s"]:
            if method in timed_out:
                result["times_s"][method] = TIMEOUT
                result["not_run"].append(method)
            else:
                print(f"  {path.stem}: {method}", flush=True)
                result["times_s"][method] = run(timeout)
                print(f"    {result['times_s'][method]}", flush=True)

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=4) + "\n")

        if result["times_s"][method] == TIMEOUT:
            timed_out.add(method)
