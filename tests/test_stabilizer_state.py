"""Compares stabilizer states to exact state vectors after every gate."""

import itertools
import random

import numpy as np
import pytest

from hlqsim.stabilizer_state import StabilizerState

SINGLE_QUBIT_GATES = {
    "h": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
    "s": np.diag([1, 1j]),
    "x": np.array([[0, 1], [1, 0]]),
    "project_to_zero": np.diag([1, 0]),
}


# 'vector' has one axis per qubit
def apply_to_vector(vector, name, qubits):
    if name == "cx":
        control, target = qubits
        vector = np.moveaxis(vector, qubits, (0, 1)).copy()
        vector[1] = vector[1][::-1].copy()
        return np.moveaxis(vector, (0, 1), qubits)
    vector = np.tensordot(SINGLE_QUBIT_GATES[name], vector, axes=(1, qubits[0]))
    return np.moveaxis(vector, 0, qubits[0])


# rows must contain a unit vector for each variable, and all data must be consistent
def check_invariants(state):
    for variable, qubit in state.pivot.items():
        assert state.rows[qubit] == 1 << variable
    for q, j in itertools.product(range(state.qubits), state.pivot):
        assert state.rows[q] >> j & 1 == state.columns[j] >> q & 1
    for i, j in itertools.product(state.pivot, repeat=2):
        assert state.quadratic[i] >> j & 1 == state.quadratic[j] >> i & 1
        assert not state.quadratic[i] >> i & 1


@pytest.mark.parametrize("projections", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_random_circuit(seed, projections):
    rng = random.Random(seed)
    n = rng.randint(1, 5)
    names = ["h", "h", "s", "x"] + ["cx", "cx"] * (n > 1)
    names += ["project_to_zero"] * projections

    state = StabilizerState(n)
    vector = np.zeros([2] * n, dtype=complex)
    vector[(0,) * n] = 1
    for _ in range(40):
        name = rng.choice(names)
        qubits = rng.sample(range(n), 2 if name == "cx" else 1)
        getattr(state, name)(*qubits)
        vector = apply_to_vector(vector, name, qubits)

        if not state.is_zero:
            check_invariants(state)
        amplitudes = [
            state.amplitude(list(x)) for x in itertools.product([0, 1], repeat=n)
        ]
        # this includes the global phase and the norm
        np.testing.assert_allclose(amplitudes, vector.flatten(), atol=1e-10)
