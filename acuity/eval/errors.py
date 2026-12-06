"""Eval errors."""

from acuity.core.errors import AcuityError


class EvalError(AcuityError):
    """Evaluation harness failure."""


class CacheMissError(EvalError):
    """Offline mode needed a response that is not cached."""


class LegibilityCeilingReached(EvalError):
    """No scene at this knob value passed the gates."""

    def __init__(self, value: float) -> None:
        super().__init__(f"no gate-passing scene found at knob value {value}")
        self.value = value
