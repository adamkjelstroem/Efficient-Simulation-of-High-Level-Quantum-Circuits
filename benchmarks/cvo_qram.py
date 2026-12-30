"""State preparation circuits of de Veras et al., https://doi.org/10.1007/s11128-022-03549-y"""

import cmath
import math
import random

from qiskit import QuantumCircuit
from qiskit.circuit.library.standard_gates import UGate



# page 7 of de Veras et al., 2022
# generate a CVO-QRAM circuit given the specified data
# The data must be normalized. Bit i of each key is stored in qubit i.
def cvoqram(data: dict):
    if not math.isclose(sum(abs(v) ** 2 for v in data.values()), 1, abs_tol=1e-9):
        raise ValueError("the data should be normalized")

    # The controls only test for ones, so loading a pattern would also affect any pattern
    # already loaded that contains it. Loading by increasing Hamming weight avoids this.
    data = dict(sorted(data.items(), key=lambda item: item[0].count("1")))

    bits = len([k for k in data][0])

    circuit = QuantumCircuit(bits + 1)  # 1 aux fixed to 1

    aux_eq_1 = bits  # index of the aux bit equal 1

    circuit.x(aux_eq_1)  # set the aux bit to 1

    old_k = "0" * bits  # optimization to help avoid sub-circuits like CX CX = I

    weights = [abs(v) ** 2 for v in data.values()]

    for entry_idx, (k, v) in enumerate(data.items()):

        changed_indexes = [i for i, (c, c_2) in enumerate(zip(k, old_k)) if c != c_2]
        one_indexes = [i for i, c in enumerate(k) if c == "1"]
        old_k = k
        ones = len(one_indexes)

        for i in changed_indexes:
            circuit.cx(aux_eq_1, i)

        # rotate the aux bit such that the loaded pattern gets amplitude v
        # and the aux bit keeps the weight of the patterns that are left
        weight_left = sum(weights[entry_idx + 1 :])
        alpha = 2 * math.atan2(abs(v), math.sqrt(weight_left))
        phi = cmath.phase(-v)
        beta = -phi

        CkU = UGate(alpha, beta, phi)
        if ones != 0:
            CkU = CkU.control(ones)  # edge case: control(0) raises error
        circuit.append(CkU, one_indexes + [aux_eq_1])

    return circuit


# random normalized data with the given number of nonzero entries
def generate_dictionary(bits: int, entries: int) -> dict:
    keys = []
    while len(keys) < entries:
        key = "".join(random.choices("01", k=bits))
        if key not in keys:
            keys.append(key)

    data = {k: complex(random.uniform(-1, 1), random.uniform(-1, 1)) for k in keys}
    total = math.sqrt(sum(abs(v) ** 2 for v in data.values()))
    return {k: v / total for k, v in data.items()}
