"""Family protocol (CONTRACTS C3)."""

from typing import Protocol, runtime_checkable

import numpy as np

from acuity.core.types import QA, Decoded, Geometry, Image, Mutant, Scene


@runtime_checkable
class Family(Protocol):
    name: str
    version: str
    skills: tuple[str, ...]
    legibility_margin: float

    def sample_scene(self, rng: np.random.Generator, scene_id: str, seed: int) -> Scene: ...

    def render(self, scene: Scene, size_px: float) -> tuple[Image, Geometry]:
        """Clean RGB uint8 HxWx3; dark on light, or declare inverted=True in style."""
        ...

    def questions(self, scene: Scene, rng: np.random.Generator) -> list[QA]: ...

    def decode(self, image: Image, geometry: Geometry) -> Decoded:
        """Pure function of pixels and layout; no access to Scene.values."""
        ...

    def answer_from_decoded(self, decoded: Decoded, qa: QA) -> str | None:
        """Recompute the canonical answer with the qa.skill logic; None if undecodable."""
        ...

    def mutants(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> list[Mutant]: ...
