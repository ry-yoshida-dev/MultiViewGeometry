from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array, IntegerArray

from ..direction_normalizer import DirectionNormalizer
from ..measurement_index_validator import MeasurementIndexValidator
from ..measurement_weight_validator import MeasurementWeightValidator


@dataclass(frozen=True, eq=False)
class ObservationRays:
    """
    World-frame rays from cameras toward the points they observe.

    Each observation of point p by camera i is the unit ray ``R_i^T f``, the
    camera-frame ray f of the keypoint rotated into the world by the camera's
    absolute rotation, such as one from rotation averaging. Positioning then
    seeks centers ``c_i`` and points ``X_p`` with ``X_p − c_i`` along each ray.

    Parameters
    ----------
    camera_indices : array_like
        Camera of each observation, with shape (O,).
    point_indices : array_like
        Point of each observation, with shape (O,).
    rays : array_like
        World-frame ray of each observation, with shape (O, 3), of any length.
    camera_count : int
        Number of cameras N.
    point_count : int
        Number of points P.
    weights : array_like, optional
        Positive weight of each observation, with shape (O,). Defaults to ones.

    Raises
    ------
    ValueError
        If an index array does not have shape (O,) or holds an index out of range,
        a ray is zero or not finite, a count is negative, or the weights are not
        positive and finite.
    """

    camera_indices: IntegerArray
    point_indices: IntegerArray
    rays: Float64Array
    camera_count: int
    point_count: int
    weights: Float64Array | None = None

    @classmethod
    def empty(cls, camera_count: int) -> ObservationRays:
        """
        Return no observations of the cameras, for positioning by directions alone.

        Parameters
        ----------
        camera_count : int
            Number of cameras N.
        """
        indices = np.zeros(0, dtype=np.int64)
        return cls(indices, indices, np.zeros((0, 3)), camera_count, 0)

    def __post_init__(self) -> None:
        """Validate the observations and store read-only copies."""
        for name, count in (
            ("camera count", self.camera_count),
            ("point count", self.point_count),
        ):
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
        cameras = MeasurementIndexValidator.validated(
            self.camera_indices, "camera indices", self.camera_count
        )
        points = MeasurementIndexValidator.validated(
            self.point_indices, "point indices", self.point_count
        )
        if len(points) != len(cameras):
            raise ValueError(
                f"Invalid point indices: must have {len(cameras)} entries to match, got {len(points)}."
            )
        rays = (
            np.zeros((0, 3))
            if len(cameras) == 0 and np.size(self.rays) == 0
            else DirectionNormalizer.unit(self.rays, "rays", len(cameras))
        )
        weights = MeasurementWeightValidator.validated(self.weights, len(cameras))
        for array in (cameras, points, rays, weights):
            array.setflags(write=False)
        object.__setattr__(self, "camera_indices", cameras)
        object.__setattr__(self, "point_indices", points)
        object.__setattr__(self, "rays", rays)
        object.__setattr__(self, "weights", weights)

    @property
    def count(self) -> int:
        """Return the number of observations O."""
        return len(self.camera_indices)

    @property
    def observation_weights(self) -> Float64Array:
        """Return the weight of each observation, ones when none were given, (O,)."""
        # Validation replaced None by ones.
        return cast(Float64Array, self.weights)

    @property
    def track_lengths(self) -> IntegerArray:
        """Return the number of observations of each point, (P,)."""
        return np.bincount(self.point_indices, minlength=self.point_count)
