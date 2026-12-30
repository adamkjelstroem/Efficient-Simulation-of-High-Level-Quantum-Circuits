"""Converts Qiskit circuits to the internal circuit format."""

import math
import re

from qiskit import QuantumCircuit

from hlqsim.diagonal_gates import CkRzGate, CkXGate, conjugate_by_h, controlled_diagonal
from hlqsim.stabilizer.gates import CXGate, HGate, SGate, XGate

# matches e.g. "x", "cx", "ccx_o0", "c3rz", "mcx_4528014672" and "mcphase".
# "_o<number>" is Qiskit's encoding of the control state; a plain numeric suffix is
# added by the QASM exporter to keep names unique.
_GATE_NAME = re.compile(
    r"(?P<controls>mc|c\d+|c*)"
    r"(?P<base>x|z|sdg|s|tdg|t|phase|p|u1|u2|u3|u|rz)"
    r"(?:_o(?P<ctrl_state>\d+))?(?:_\d+)?"
)

# diagonal gates of the form diag(1, e^{i*angle}) with a fixed angle
_FIXED_PHASES = {
    "z": math.pi,
    "s": math.pi / 2,
    "sdg": -math.pi / 2,
    "t": math.pi / 4,
    "tdg": -math.pi / 4,
}


# convert from qiskit format to the internal format
# the result is equal to the input up to global phase
def from_qiskit(circuit: QuantumCircuit) -> tuple[list, int]:
    output = []
    for el in circuit.data:
        qubits = [circuit.find_bit(q).index for q in el.qubits]
        output += _convert_operation(el.operation, qubits)
    return output, circuit.num_qubits


def _convert_operation(op, qubits: list) -> list:
    if op.name in ("id", "barrier", "delay"):
        return []
    if op.name == "h":
        return [HGate(qubits[0])]
    if op.name == "y":  # Y = iXZ
        return _phase(qubits, math.pi) + [XGate(qubits[0])]
    if op.name == "sx":  # sqrt(X) = HSH
        return conjugate_by_h(_phase(qubits, math.pi / 2), qubits[0])
    if op.name == "sxdg":
        return conjugate_by_h(_phase(qubits, -math.pi / 2), qubits[0])
    if op.name == "swap":
        a, b = qubits
        return [CXGate(b, a), CXGate(a, b), CXGate(b, a)]

    match = _GATE_NAME.fullmatch(op.name)
    if match is not None and _control_count(match["controls"], qubits) == (
        len(qubits) - 1
    ):
        return _convert_controlled_gate(op, match, qubits)

    # not natively supported, so use the definition of the gate, if there is one
    definition = getattr(op, "definition", None)
    if definition is None:
        raise NotImplementedError(f"unsupported instruction: {op.name}")

    output = []
    for el in definition.data:
        inner = [qubits[definition.find_bit(q).index] for q in el.qubits]
        output += _convert_operation(el.operation, inner)
    return output


def _control_count(prefix: str, qubits: list) -> int:
    if prefix == "mc":
        return len(qubits) - 1
    if prefix[1:].isdigit():
        return int(prefix[1:])
    return len(prefix)


def _convert_controlled_gate(op, match, qubits: list) -> list:
    controls, target = qubits[:-1], qubits[-1]
    base = match["base"]
    params = [float(p) for p in op.params]

    if base == "x":
        output = _controlled_x(controls, target)
    elif base in _FIXED_PHASES:
        output = _phase(qubits, _FIXED_PHASES[base])
    elif base in ("p", "phase", "u1"):
        output = _phase(qubits, params[0])
    elif base == "rz":
        output = _controlled_diagonal(controls, target, -params[0] / 2, params[0] / 2)
    elif base == "u2":
        output = _controlled_u(controls, target, math.pi / 2, *params)
    else:  # u, u3. Qiskit's "cu" has a fourth parameter: a phase on the control
        output = _controlled_u(controls, target, *params)

    # bit i of ctrl_state is the value that control i must have; the default is all ones
    ctrl_state = getattr(op, "ctrl_state", None)
    if ctrl_state is None:
        ctrl_state = match["ctrl_state"]
    if ctrl_state is None:
        return output
    flips = [XGate(c) for i, c in enumerate(controls) if not int(ctrl_state) >> i & 1]
    return flips + output + flips


def _is_multiple(angle: float, unit: float) -> bool:
    return math.isclose(angle / unit, round(angle / unit), abs_tol=1e-12)


# multiplies the all-ones state on 'qubits' by e^{i*angle}
# uses Clifford gates when possible, since these do not increase the circuit rank
def _phase(qubits: list, angle: float) -> list:
    if _is_multiple(angle, 2 * math.pi):
        return []
    if len(qubits) == 1 and _is_multiple(angle, math.pi / 2):
        return [SGate(qubits[0])] * (round(angle / (math.pi / 2)) % 4)
    if len(qubits) == 2 and _is_multiple(angle, math.pi):
        control, target = qubits
        return conjugate_by_h([CXGate(target, control)], target)
    return [CkRzGate(qubits, angle)]


def _controlled_x(controls: list, target: int) -> list:
    if len(controls) == 0:
        return [XGate(target)]
    if len(controls) == 1:
        return [CXGate(target, controls[0])]  # NOTE CXGate takes the target first
    return CkXGate(controls + [target])


# applies diag(e^{i*angle_0}, e^{i*angle_1}) to the target if all controls are 1
def _controlled_diagonal(
    controls: list, target: int, angle_0: float, angle_1: float
) -> list:
    if len(controls) == 0:  # angle_0 is a global phase
        return _phase([target], angle_1 - angle_0)
    if _is_multiple(angle_0, 2 * math.pi):
        return _phase(controls + [target], angle_1)
    if _is_multiple(angle_1 - angle_0, 2 * math.pi):
        return _phase(controls, angle_0)

    return [controlled_diagonal(controls + [target], angle_0, angle_1)]


# C^k U for U = e^{i*gamma} U(theta, phi, lam), in the convention of Qiskit's UGate:
# U(theta, phi, lam) = e^{-i*theta/2} P(phi) S H P(theta) H S^dagger P(lam)
# S and H need no controls, as they cancel when P(theta) is not applied.
def _controlled_u(
    controls: list,
    target: int,
    theta: float,
    phi: float,
    lam: float,
    gamma: float = 0,
) -> list:
    qubits = controls + [target]
    phase = gamma - theta / 2

    output = _phase(qubits, lam)
    rotation = _phase(qubits, theta)
    if rotation:
        output += _phase([target], -math.pi / 2)
        output += conjugate_by_h(rotation, target)
        output += _phase([target], math.pi / 2)
    return output + _controlled_diagonal(controls, target, phase, phase + phi)
