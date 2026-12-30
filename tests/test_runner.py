"""Checks the time and memory limits of the benchmark runner."""

import time

import pytest
from qiskit import QuantumCircuit

from benchmarks import runner


def _use_memory():
    blocks = []
    while True:
        blocks.append(bytearray(b"1" * 2**25))
        time.sleep(0.02)


def _fail():
    raise RuntimeError("no result")


def _succeed(value):
    return "ok", value


def test_result_is_returned():
    assert runner.run_with_timeout(_succeed, (3,), 30) == 3


def test_time_limit():
    assert runner.run_with_timeout(time.sleep, (30,), 1) == runner.TIMEOUT


def test_memory_limit(monkeypatch):
    monkeypatch.setattr(runner, "MAX_MEMORY_MB", 500)
    assert runner.run_with_timeout(_use_memory, (), 30) == runner.OUT_OF_MEMORY


def test_errors_are_reported():
    assert runner.run_with_timeout(_fail, (), 30) == runner.UNSUPPORTED


@pytest.mark.parametrize("method", runner.QISKIT_METHODS)
def test_qiskit_methods_run(method):
    circuit = QuantumCircuit(3)
    circuit.h([0, 1])
    circuit.ccx(0, 1, 2)
    circuit.p(0.3, 2)
    assert isinstance(runner.run_qiskit(circuit, method, 60), float)
