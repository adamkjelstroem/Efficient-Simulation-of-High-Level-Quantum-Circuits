"""Grover search for a single marked entry, and for solutions of a CNF formula."""

from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate

from hlqsim import C_phi_XGateCNF, C_phi_XGateSingleTrueEntry, HGate, XGate

# The diffusion step is the same for all circuits below: up to global phase, it flips the
# sign of the uniform superposition, using that the target qubit is in the state ket{-}.


def gen_grover_circuit_internal_format(fn_bitcnt: int, true_entry: str, repetitions):
    n = fn_bitcnt + 1  # 1 target bit
    circuit = []

    # set target bit to ket{-}
    circuit = circuit + [XGate(n - 1), HGate(n - 1)]

    # initial round of H gates
    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    for _ in range(repetitions):
        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], true_entry
        )

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], "0" * fn_bitcnt
        )

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def gen_grover_as_qiskit(fn_bitcnt: int, true_entry: str, repetitions):
    n = fn_bitcnt + 1
    qs = QuantumCircuit(fn_bitcnt + 1)
    qs.x(n - 1)
    qs.h(n - 1)
    for i in range(fn_bitcnt):
        qs.h(i)

    for _ in range(repetitions):
        # NOTE Qiskit puts the control state of the first qubit last
        qs.append(
            MCXGate(fn_bitcnt, ctrl_state=true_entry[::-1]),
            [i for i in range(fn_bitcnt + 1)],
        )

        for i in range(fn_bitcnt):
            qs.h(i)

        qs.append(MCXGate(fn_bitcnt, ctrl_state=0), [i for i in range(fn_bitcnt + 1)])

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


def gen_grover_CNF_circuit_internal_format(repetitions, CNF_instance: list[str]):

    n = sum([len(x) for x in CNF_instance]) + 1
    fn_bitcnt = n - 1
    circuit = []

    circuit = circuit + [XGate(n - 1), HGate(n - 1)]

    # initial round of H gates
    circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    for _ in range(repetitions):
        circuit = circuit + C_phi_XGateCNF([i for i in range(n)], CNF_instance)

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

        circuit = circuit + C_phi_XGateSingleTrueEntry(
            [i for i in range(n)], "0" * fn_bitcnt
        )

        circuit = circuit + [HGate(i) for i in range(fn_bitcnt)]

    return circuit


def gen_grover_CNF_circuit_as_qiskit(repetitions, CNF_instance: list[str]):
    ancillas = len(CNF_instance) + 1
    fn_bitcnt = sum([len(x) for x in CNF_instance])
    n = fn_bitcnt + ancillas

    ancilla_idx = fn_bitcnt

    target = n - 1  # the target qubit

    qs = QuantumCircuit(n)
    qs.x(target)  # initialize target using |0> -X-> -H-> |->
    qs.h(target)
    for i in range(fn_bitcnt):
        qs.h(i)

    for _ in range(repetitions):
        offset = 0
        for i, el in enumerate(CNF_instance):
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)
            qs.mcx([offset + j for j in range(len(el))], ancilla_idx + i)
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)

            qs.x(ancilla_idx + i)

            offset += len(el)

        # then use C^k X to combine them
        qs.mcx([ancilla_idx + j for j in range(len(CNF_instance))], target)

        # then uncompute
        offset = 0
        for i, el in enumerate(CNF_instance):
            qs.x(ancilla_idx + i)

            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)
            qs.mcx([offset + j for j in range(len(el))], ancilla_idx + i)
            for j, e in enumerate(el):
                if e == "0":
                    qs.x(offset + j)

            offset += len(el)

        for i in range(fn_bitcnt):
            qs.h(i)

        qs.append(
            MCXGate(fn_bitcnt, ctrl_state=0), [i for i in range(fn_bitcnt)] + [target]
        )

        for i in range(fn_bitcnt):
            qs.h(i)

    return qs


# a CNF formula with 3 clauses over disjoint variables; see C_phi_XGateCNF
def cnf_instance(variables: int) -> list[str]:
    third = variables // 3
    return [("01" * n)[:n] for n in (third, third, variables - 2 * third)]
