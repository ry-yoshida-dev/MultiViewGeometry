from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from .direction_normalizer import DirectionNormalizer


@dataclass(frozen=True, eq=False)
class RayPairs:
    """
    Corresponding viewing rays of two cameras, each in its own camera frame.

    Parameters
    ----------
    first, second : array_like
        Ray directions with shape (N, 3) in the first and second camera frames,
        such as unprojected pixels of any camera model. They are scaled to unit
        length.

    Raises
    ------
    ValueError
        If a shape is not (N, 3), the counts differ, or a ray is zero or not
        finite.
    """

    first: Float64Array
    second: Float64Array

    def __post_init__(self) -> None:
        """Validate the rays and store read-only unit copies."""
        first = DirectionNormalizer.unit(self.first, "first rays")
        second = DirectionNormalizer.unit(self.second, "second rays", len(first))
        for array in (first, second):
            array.setflags(write=False)
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)

    @property
    def count(self) -> int:
        """Return the number of correspondences N."""
        return len(self.first)

    @property
    def rows(self) -> Float64Array:
        """Return the rows ``[first, second]`` with shape (N, 6)."""
        return np.concatenate([self.first, self.second], axis=1)
