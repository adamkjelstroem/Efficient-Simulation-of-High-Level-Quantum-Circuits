from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import XGate
import numpy as np
import os
import qiskit.qasm2 as qasm


def comparator_circuit(
    register_x: QuantumRegister,
    register_y: QuantumRegister,
    output_register: QuantumRegister,
    eq_anc,
    circuit,
):
    """comparator circuit for B > A, input is number of qubits for comparison
    and output is the comparator circuit"""
    num_qubits = len(register_x)
    circuit = QuantumCircuit(*circuit.qregs)

    # For comparator of two sequences A[0]A[1]...A[n] and B[0]B[1]...B[n]:
    # We first compute equality gates for each A[k] and B[k] as X[k]
    # Second we use equalities for comparision as follows:
    # (X[n]...X[1] B[0] ~A[0]) or (X[n]...X[2] B[1] ~A[1]) ... (X[n] B[n-1] ~A[n-1]) or (B[n] ~A[n])

    # Computing equality X gates first:
    for i in range(1, num_qubits):
        circuit.ccx(register_x[i], register_y[i], eq_anc[i], "11")
        circuit.ccx(register_x[i], register_y[i], eq_anc[i], "00")

    # circuit.barrier()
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


# size is the size of each bit string to compare
def gen_circuit(size):

    A_reg = [j for j in range(size)]
    B_reg = [j + size for j in range(size)]

    eq_anc = [j + size * 2 for j in range(size)]
    output_register = [size * 3]

    circuit = QuantumCircuit(size * 3 + 1)

    # run this on a superposition
    for j in range(size):
        circuit.h(A_reg[j])

    for j in range(size):
        circuit.h(B_reg[j])

    # circuit.barrier()

    compare_circuit = comparator_circuit(A_reg, B_reg, output_register, eq_anc, circuit)

    circuit = circuit.compose(compare_circuit)

    return circuit


# x, y are the lists of bits encoding x,y.
# target is a bit s.t. after computation, target=x >_lex y
# NOTE: the lex. highest bit is the first bit in x, y respectively
def comparator_circuit_high_level(x: list, y: list, target):
    from gates.cliffords import (
        CXGate,
        HGate,
        XGate,
    )
    from simulator import DiagonalGate

    assert len(x) == len(y)

    bits_for_diagonal_gate = x + y + [target]

    # uniform superposition
    psi_ = [HGate(t) for t in range(len(bits_for_diagonal_gate))]
    c = 1

    magic_state = [(c, psi_)]

    for i in range(len(x)):
        psi_i = []
        for j in range(len(x)):
            if j < i:
                psi_i.append(HGate(j))
                psi_i.append(CXGate(j + len(x), j))
            elif j == i:
                psi_i.append(XGate(i))
            else:
                psi_i.append(HGate(j))
        c_i = 1  # TODO work out this constant
        magic_state.append((c_i, psi_i))

    return [HGate(i) for i in bits_for_diagonal_gate] + [
        DiagonalGate(bits_for_diagonal_gate, magic_state),
        HGate(target),
    ]
