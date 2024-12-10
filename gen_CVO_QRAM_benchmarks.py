import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library.standard_gates import UGate

from qclib.util import _compute_matrix_angles

import qiskit.qasm2 as qasm

import random
import os

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import XGate


# page 7 of de Veras et al., 2022
# generate a CVO-QRAM circuit given the specified data
def cvoqram(data: dict):
    bits = len([k for k in data][0])

    circuit = QuantumCircuit(bits + 1)  # 1 aux fixed to 1

    aux_eq_1 = bits  # index of the aux bit equal 1

    circuit.x(aux_eq_1)  # set the aux bit to 1

    items_left = len(data.items())

    old_k = "0" * bits  # optimization to help avoid sub-circuits like CX CX = I

    lambda_k = 1

    for k, v in data.items():

        norm = v.real**2 + v.imag**2  # |v|^2

        items_left -= 1
        changed_indexes = [i for i, (c, c_2) in enumerate(zip(k, old_k)) if c != c_2]
        one_indexes = [i for i, c in enumerate(k) if c == "1"]
        old_k = k
        ones = len(one_indexes)

        for i in changed_indexes:
            circuit.cx(aux_eq_1, i)

        alpha, beta, phi = _compute_matrix_angles(v, lambda_k)

        lambda_k = lambda_k - norm
        if lambda_k < 0:
            print("err:", lambda_k)  # it's ok if it's within machine eps of 0
            lambda_k = 0

        # alpha = 2*math.acos(math.sqrt(lambda_k))
        # beta = -cmath.phase(v)
        # phi = -beta

        CkU = UGate(alpha, beta, phi)
        if ones != 0:
            CkU = CkU.control(ones)  # edge case: control(0) raises error
        circuit.append(CkU, one_indexes + [aux_eq_1])

    return circuit


def generate_dictionary(bits, entries):
    def generate_unique_bit_strings(number, length):
        # Create a set to store unique strings
        unique_strings = set()

        # Generate strings until we have k unique ones
        while len(unique_strings) < number:
            # Generate a random string of length n
            random_string = "".join(random.choices("01", k=length))
            unique_strings.add(random_string)

        return list(unique_strings)

    def random_complex():
        return complex(random.uniform(-1, 1), random.uniform(-1, 1))

    # random.seed(2) # fixed seed

    return {k: random_complex() for k in generate_unique_bit_strings(entries, bits)}


def generate_CVO_QRAM_benchmarks():
    for qubits in [5, 10, 20, 50, 100, 200, 500, 1000]:  # TODO 1000
        for entries in [1, 2, 3, 4]:
            circuit = cvoqram(generate_dictionary(qubits, entries))

            filename = f"benchmarks/bits-{qubits}_targetbits-{qubits}_rotatedentries-{entries}.qasm"
            if os.path.exists(filename):
                print(
                    f"skipping benchmark: {filename} because it has already been generated"
                )
                continue

            try:
                with open(filename, "x") as file:
                    file.write(qasm.dumps(circuit))
            except FileExistsError:
                continue


def comparator_circuit(
    register_x: QuantumRegister,
    register_y: QuantumRegister,
    output_register: QuantumRegister,
    eq_anc,
    circuit,
):
    """comparator circuit for B > A, input is number of qubits for comparison
    and output is the comparator circuit"""
    num_qubits = register_x.size
    assert register_y.size == num_qubits
    assert eq_anc.size == num_qubits
    circuit = QuantumCircuit(*circuit.qregs)

    # For comparator of two sequences A[0]A[1]...A[n] and B[0]B[1]...B[n]:
    # We first compute equality gates for each A[k] and B[k] as X[k]
    # Second we use equalities for comparision as follows:
    # (X[n]...X[1] B[0] ~A[0]) or (X[n]...X[2] B[1] ~A[1]) ... (X[n] B[n-1] ~A[n-1]) or (B[n] ~A[n])

    # Computing equality X gates first:
    for i in range(1, num_qubits):
        circuit.ccx(register_x[i], register_y[i], eq_anc[i], "11")
        circuit.ccx(register_x[i], register_y[i], eq_anc[i], "00")

    circuit.barrier()
    # Adding composite equality gates with inequality conjunction:
    for i in range(num_qubits):
        # for ith qubit, we encode the term : (~A[i] B[i] X[i+1]...X[n])
        control_qubits = [register_x[i], register_y[i]]
        control_string = "01"
        composite_equality_qubits = eq_anc[i + 1 :]
        control_qubits.extend(composite_equality_qubits)
        control_string += "1" * len(composite_equality_qubits)
        # reverse control string, due to "uh" qiskit:
        control_string = control_string[::-1]
        toffoli_gate = XGate().control(
            num_ctrl_qubits=len(composite_equality_qubits) + 2,
            ctrl_state=control_string,
        )
        circuit.append(
            toffoli_gate,
            control_qubits + [output_register],
        )
    return circuit


if __name__ == "__main__":
    # generate instances
    generate_CVO_QRAM_benchmarks()
