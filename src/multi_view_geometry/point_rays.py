from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .direction_normalizer import DirectionNormalizer


@dataclass(frozen=True, eq=False)
class PointRays:
    """
    Known 3D points and the camera rays that observe them.

    Parameters
    ----------
    rays : array_like
        Ray directions with shape (N, 3) in the camera frame, scaled to unit
        length.
    points : array_like
        Observed points with shape (N, 3) in the world frame.

    Raises
    ------
    ValueError
        If a shape is not (N, 3), the counts differ, a ray is zero, or a value is
        not finite.
    """

    rays: Float64Array
    points: Float64Array

    def __post_init__(self) -> None:
        """Validate the data and store read-only copies."""
        rays = DirectionNormalizer.unit(self.rays, "rays")
        points = DirectionNormalizer.vectors(self.points, "points", len(rays))
        for array in (rays, points):
            array.setflags(write=False)
        object.__setattr__(self, "rays", rays)
        object.__setattr__(self, "points", points)

    @property
    def count(self) -> int:
        """Return the number of correspondences N."""
        return len(self.rays)

    @property
    def rows(self) -> Float64Array:
        """Return the rows ``[rays, points]`` with shape (N, 6)."""
        return np.concatenate([self.rays, self.points], axis=1)
