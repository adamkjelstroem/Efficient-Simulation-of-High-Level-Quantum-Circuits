# TODO take inspiration from gen_CVO_QRAM_benchmarks.py for this


from qiskit import QuantumCircuit
from simulator import C_phi_RzGate
from simulator import HGate
from simulator import simulate
import math
import time


# generate circuits of the form H^{otimes 5} C_\varphi X H^{otimes 5}
# for different choices of varphi: {0,1}^5 \arrow {0,1}


# fn_bitcount: number of bits in the input domain
# truth_table_string: truth table encoded as a bit-string
def gen_circuit(fn_bitcnt: int, truth_table_string: str):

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


circuit = gen_circuit(5, "0" * 30 + "11")

(t, _) = timer(lambda: simulate(circuit, "0" * 6))

print(t)
