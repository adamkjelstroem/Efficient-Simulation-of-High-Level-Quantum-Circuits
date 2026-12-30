"""Checks that the benchmark circuits compute what they claim to on small instances."""

import math
import random

import numpy as np
import pytest
from test_simulator import (
    assert_equal_up_to_global_phase,
    bitstrings,
    simulate_all,
    statevector,
)

import bench_grover
import bench_oracle
import gen_comparator_benchmarks as comparator
import gen_CVO_QRAM_benchmarks as cvo_qram
import simulator


# the state vector on the first n qubits, given that all other qubits end in |0>
def statevector_without_ancillas(circuit, n):
    state = statevector(circuit).reshape(2**n, -1)
    np.testing.assert_allclose(state[:, 1:], 0, atol=1e-8)
    return state[:, 0]


@pytest.mark.parametrize("size", [1, 2, 3])
def test_comparator(size):
    n = 2 * size + 1

    # compare the distribution over A, B and the output
    # NOTE the ancillas of the qiskit circuit are not uncomputed, so phases are ignored
    qiskit = statevector(comparator.gen_circuit(size)).reshape(4**size, 2**size, 2)
    expected = (abs(qiskit) ** 2).sum(axis=1).flatten()

    actual = simulate_all(comparator.gen_circuit_high_level(size), n)
    np.testing.assert_allclose(abs(actual) ** 2, expected, atol=1e-8)


@pytest.mark.parametrize("size", [1, 2, 3])
def test_high_level_comparator_is_lexicographic(size):
    x, y = list(range(size)), list(range(size, 2 * size))
    circuit = comparator.comparator_circuit_high_level(x, y, 2 * size)
    expected = [
        (bits[-1] == (bits[:size] > bits[size:-1])) / 2**size
        for bits in bitstrings(2 * size + 1)
    ]
    assert_equal_up_to_global_phase(
        simulate_all(circuit, 2 * size + 1), np.array(expected)
    )


@pytest.mark.parametrize("entries", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_cvo_qram_prepares_the_data(entries, seed):
    random.seed(seed)
    bits = 4
    data = cvo_qram.generate_dictionary(bits, entries)
    expected = np.zeros(2 ** (bits + 1), dtype=complex)
    for key, value in data.items():
        expected[int(key + "0", 2)] = value  # the aux bit ends in 0
    assert_equal_up_to_global_phase(statevector(cvo_qram.cvoqram(data)), expected)


def test_cvo_qram_rejects_unnormalized_data():
    with pytest.raises(ValueError):
        cvo_qram.cvoqram({"01": 1j, "10": 1})


@pytest.mark.parametrize("entry", ["11", "01", "101"])
@pytest.mark.parametrize("repetitions", [1, 2])
def test_grover(entry, repetitions):
    bits = len(entry)
    state = simulate_all(
        bench_grover.gen_grover_circuit_internal_format(bits, entry, repetitions),
        bits + 1,
    )
    assert_equal_up_to_global_phase(
        state, statevector(bench_grover.gen_grover_as_qiskit(bits, entry, repetitions))
    )

    # the textbook success probability
    probability = (abs(state.reshape(-1, 2)) ** 2).sum(axis=1)[int(entry, 2)]
    angle = math.asin(2 ** (-bits / 2))
    assert probability == pytest.approx(math.sin((2 * repetitions + 1) * angle) ** 2)


@pytest.mark.parametrize("patterns", [["0", "1"], ["01", "1"], ["0", "1", "0"]])
@pytest.mark.parametrize("repetitions", [1, 2])
def test_grover_cnf(patterns, repetitions):
    bits = sum(map(len, patterns))
    internal = bench_grover.gen_grover_CNF_circuit_internal_format(
        repetitions, patterns
    )
    qiskit = bench_grover.gen_grover_CNF_circuit_as_qiskit(repetitions, patterns)

    # the target is the last qubit, after the ancillas
    state = statevector(qiskit).reshape(2**bits, -1, 2)
    np.testing.assert_allclose(state[:, 1:], 0, atol=1e-8)
    assert_equal_up_to_global_phase(
        simulate_all(internal, bits + 1), state[:, 0].flatten()
    )


# small files in the two styles that occur in the STG benchmark suite
AND_LOW_TCOUNT = """
	operation Function8000LowTCount(controls : Qubit[], target : Qubit): Unit
	{
		using ( anc =  Qubit[2] )
	  {
	    ApplyAnd(controls[0], controls[1], anc[0]);
	    ApplyAnd(controls[2], controls[3], anc[1]);
	    ApplyAnd(anc[0], anc[1], target);
	    Adjoint ApplyAnd(controls[2], controls[3], anc[1]);
	    Adjoint ApplyAnd(controls[0], controls[1], anc[0]);
	    X(target);
	  }
	}
"""
XOR_LOW_QUBIT = """
	operation Function5a5aLowQubit(): Unit
	{
		using (qs = Qubit[5])
		{
			H (qs[0]);
			CNOT  (qs[0],  qs[2]);
			Z (qs[0]);
			S (qs[0]);
			Adjoint S (qs[0]);
			T (qs[0]);
			Adjoint T (qs[0]);
			CNOT  (qs[0],  qs[2]);
			H (qs[0]);
			CNOT  (qs[1],  qs[0]);
			CNOT  (qs[4],  qs[0]);
		}
	}
"""


@pytest.fixture
def oracles(tmp_path):
    result = []
    for name, content in (
        ("Function8000LowTCount.qs", AND_LOW_TCOUNT),
        ("Function5a5aLowQubit.qs", XOR_LOW_QUBIT),
    ):
        path = tmp_path / name
        path.write_text(content)
        result.append(bench_oracle.parse_dot_qs_file(str(path)))
    return result


def test_parse_qs(oracles):
    inputs = bitstrings(4)
    nand, xnor = [oracle.truth_table() for oracle in oracles]
    assert nand == "".join(str(1 - int(all(x))) for x in inputs)
    assert xnor == "".join(str(1 - (x[0] ^ x[3])) for x in inputs)


def test_parse_qs_rejects_unknown_gates(tmp_path):
    path = tmp_path / "Function8000LowQubit.qs"
    path.write_text("using (qs = Qubit[5])\nRx (qs[0]);\n")
    with pytest.raises(ValueError):
        bench_oracle.parse_dot_qs_file(str(path))


def test_chained_oracles(oracles):
    selected = [oracles[1], oracles[0]]  # two different input/target layouts
    internal, n = bench_oracle.chained_oracles_internal_format(
        [oracle.truth_table() for oracle in selected]
    )
    assert n == 9
    expected = statevector_without_ancillas(
        bench_oracle.chained_oracles_as_qiskit(selected), n
    )
    # simulating all 2^9 amplitudes is slow, so compare a sample
    rng = random.Random(0)
    sample = rng.sample(np.flatnonzero(abs(expected) > 1e-8).tolist(), 12)
    sample += rng.sample(np.flatnonzero(abs(expected) < 1e-8).tolist(), 4)
    actual = [simulator.simulate(internal, format(i, f"0{n}b")) for i in sample]
    np.testing.assert_allclose(actual, expected[sample], atol=1e-8)
