"""Paper numerical core, extracted without changing the retained definitions."""

from dataclasses import dataclass

from typing import Callable

from .fingerprint_degradation import FloatImage, validate_image

@dataclass(frozen=True)
class Simulation:
    conditions: tuple[tuple[str, str], ...]
    configuration: dict
    apply: Callable[[FloatImage, str, str, str, int], tuple[FloatImage, object]]

    def __post_init__(self) -> None:
        if not self.configuration or not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Custom simulation requires provenance and unique nonempty conditions.")
        if ("identity", "none") not in self.conditions:
            raise ValueError("Custom simulation must include the identity control.")

    def degrade(self, x: FloatImage, relative: str, family: str, severity: str, seed: int) -> tuple[FloatImage, object]:
        if (family, severity) not in self.conditions:
            raise ValueError(f"Condition not declared in simulation: {family}/{severity}")
        validate_image(x)
        y, metadata = self.apply(x, relative, family, severity, seed)
        validate_image(y)
        if y.shape != x.shape:
            raise ValueError("Custom simulation changed native image geometry.")
        return y, metadata
