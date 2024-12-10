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


def gen_circuit(num_qubits):

    A = np.random.randint(0, 2, num_qubits)
    B = np.random.randint(0, 2, num_qubits)

    A_reg = QuantumRegister(num_qubits, "A")
    B_reg = QuantumRegister(num_qubits, "B")

    output_register = QuantumRegister(1, "output_register")
    eq_anc = QuantumRegister(num_qubits, "eq_anc")

    circuit = QuantumCircuit(A_reg, B_reg, eq_anc, output_register)

    # run this on a superposition
    for j in range(A.size):
        circuit.h(A_reg[j])

    for j in range(B.size):
        circuit.h(B_reg[j])

    circuit.barrier()

    compare_circuit = comparator_circuit(A_reg, B_reg, output_register, eq_anc, circuit)

    circuit = circuit.compose(compare_circuit)

    return circuit


def generate_comparator_benchmarks():
    for double_qubits in [5, 10, 20, 50, 100, 200, 500, 1000]:
        qubits = double_qubits // 2
        # NOTE we need TWO bit strings of length 'qubits', hence the division by 2

        filename = f"benchmarks_comparator/bits-{qubits}.qasm"
        if os.path.exists(filename):
            print(
                f"skipping benchmark: {filename} because it has already been generated"
            )
            continue

        circuit = gen_circuit(qubits)

        try:
            with open(filename, "x") as file:
                file.write(qasm.dumps(circuit))
        except FileExistsError:
            continue


if __name__ == "__main__":
    # generate instances
    generate_comparator_benchmarks()
