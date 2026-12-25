from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt
from array_type import Float64Array


@dataclass(frozen=True)
class WorldPoints:
    """Points that follow a transform of the world, the simplest `WorldTransformable`."""

    points: Float64Array

    def transform_world(
        self,
        rotation_matrix: npt.ArrayLike,
        translation: npt.ArrayLike,
        scale: float = 1.0,
    ) -> Self:
        """Return the points after moving the world by ``x' = scale * Q @ x + d``."""
        rotation = np.asarray(rotation_matrix, dtype=np.float64)
        moved = scale * self.points @ rotation.T + np.asarray(translation)
        return type(self)(np.asarray(moved, dtype=np.float64))
