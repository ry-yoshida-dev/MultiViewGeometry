from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .direction_normalizer import DirectionNormalizer


@dataclass(frozen=True, eq=False)
class ViewRays:
    """
    Rays in the world frame from camera centers toward observations.

    Parameters
    ----------
    centers : array_like
        Camera centers with shape (N, 3).
    directions : array_like
        Ray directions with shape (N, 3) in the world frame, scaled to unit
        length.

    Raises
    ------
    ValueError
        If a shape is not (N, 3), the counts differ, a direction is zero, or a
        value is not finite.
    """

    centers: Float64Array
    directions: Float64Array

    def __post_init__(self) -> None:
        """Validate the rays and store read-only copies."""
        centers = DirectionNormalizer.vectors(self.centers, "centers")
        directions = DirectionNormalizer.unit(
            self.directions, "directions", len(centers)
        )
        for array in (centers, directions):
            array.setflags(write=False)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "directions", directions)

    @property
    def count(self) -> int:
        """Return the number of rays N."""
        return len(self.centers)

    @property
    def rows(self) -> Float64Array:
        """Return the rows ``[centers, directions]`` with shape (N, 6)."""
        return np.concatenate([self.centers, self.directions], axis=1)
