"""Clifford gates, which can be applied to stabilizer states."""

from dataclasses import dataclass

from hlqsim.stabilizer_state import StabilizerState


@dataclass(frozen=True)
class HGate:
    target: int

    def apply(self, state: StabilizerState, offset: int = 0):
        """Applies the gate, where 'offset' is added to the indices of the qubits."""
        state.h(self.target + offset)


@dataclass(frozen=True)
class SGate:
    target: int

    def apply(self, state: StabilizerState, offset: int = 0):
        state.s(self.target + offset)


@dataclass(frozen=True)
class XGate:
    target: int

    def apply(self, state: StabilizerState, offset: int = 0):
        state.x(self.target + offset)


@dataclass(frozen=True)
class CXGate:
    control: int
    target: int

    def apply(self, state: StabilizerState, offset: int = 0):
        state.cx(self.control + offset, self.target + offset)
