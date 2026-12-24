from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import Float64Array, IntegerArray

from ..linear_algebra import LinearAlgebra
from ..view_rays import ViewRays
from .triangulated_points import TriangulatedPoints


@dataclass(frozen=True)
class RayTriangulator:
    """
    Intersect the rays of many points at once by least squares.

    Each point minimizes the sum of squared distances to its rays. It is the
    vectorized counterpart of :class:`TriangulationSolver` for rays without
    outliers, such as the tracks of a reconstruction before bundle adjustment.

    Parameters
    ----------
    condition_limit : float, default 1e12
        Largest condition number of a point's normal matrix; points above it are
        undetermined.

    Raises
    ------
    ValueError
        If the condition limit is not greater than 1.
    """

    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (np.isfinite(self.condition_limit) and self.condition_limit > 1.0):
            raise ValueError(
                f"Invalid condition limit: must be finite and greater than 1, got {self.condition_limit}."
            )

    def triangulate(
        self,
        rays: ViewRays,
        point_indices: npt.ArrayLike,
        point_count: int | None = None,
    ) -> TriangulatedPoints:
        """
        Intersect the rays of each point.

        Parameters
        ----------
        rays : ViewRays
            Rays with shape (O,) of all points.
        point_indices : array_like
            Point of each ray, with shape (O,).
        point_count : int, optional
            Number of points M. Defaults to the largest index plus one.

        Returns
        -------
        TriangulatedPoints
            Points, triangulation angles, and validity, with M entries.

        Raises
        ------
        ValueError
            If the indices do not have shape (O,), are not non-negative integers,
            or reach the point count.
        """
        indices = np.asarray(point_indices)
        if indices.shape != (rays.count,):
            raise ValueError(
                f"Invalid point indices: must have shape ({rays.count},), got shape {indices.shape}."
            )
        if indices.size > 0 and not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Invalid point indices: must be integers.")
        indices = indices.astype(np.int64)
        count = (
            point_count
            if point_count is not None
            else (int(np.max(indices)) + 1 if indices.size > 0 else 0)
        )
        if np.any(np.less(indices, 0)) or np.any(np.greater_equal(indices, count)):
            raise ValueError(f"Invalid point indices: must lie in [0, {count}).")
        projectors = (
            np.eye(3) - rays.directions[:, :, None] * rays.directions[:, None, :]
        )
        targets = np.squeeze(projectors @ rays.centers[:, :, None], -1)
        normals = self._sums(projectors.reshape(-1, 9), indices, count, 9).reshape(
            -1, 3, 3
        )
        sums = self._sums(targets, indices, count, 3)
        is_determined = np.less(
            LinearAlgebra.condition_numbers(normals), self.condition_limit
        )
        safe = np.where(is_determined[:, None, None], normals, np.eye(3))
        points = np.linalg.solve(safe, sums[:, :, None])[..., 0]
        points[~is_determined] = np.nan
        offsets = points[indices] - rays.centers
        depths = np.sum(offsets * rays.directions, axis=-1)
        is_behind = np.zeros(count, dtype=np.bool_)
        is_behind[indices[np.less_equal(depths, 0.0)]] = True
        angles = self._largest_angles(offsets, indices, count)
        return TriangulatedPoints(
            points=points,
            triangulation_angles=angles,
            is_valid=np.logical_and(is_determined, np.logical_not(is_behind)),
        )

    @staticmethod
    def _sums(
        values: Float64Array, indices: IntegerArray, count: int, width: int
    ) -> Float64Array:
        slots = indices[:, None] * width + np.arange(width)
        sums = np.bincount(
            slots.ravel(), weights=values.ravel(), minlength=count * width
        )
        return cast(Float64Array, sums).reshape(count, width)

    @staticmethod
    def _largest_angles(
        offsets: Float64Array, indices: IntegerArray, count: int
    ) -> Float64Array:
        order = np.argsort(indices, kind="stable")
        sorted_indices = indices[order]
        with np.errstate(divide="ignore", invalid="ignore"):
            directions = offsets[order] / np.linalg.norm(
                offsets[order], axis=-1, keepdims=True
            )
        ends = np.searchsorted(sorted_indices, sorted_indices, side="right")
        partners = ends - np.arange(len(order)) - 1
        first = np.repeat(np.arange(len(order)), partners)
        starts = np.cumsum(partners) - partners
        second = first + 1 + np.arange(len(first)) - np.repeat(starts, partners)
        cosines = np.sum(directions[first] * directions[second], axis=-1)
        angles = np.arccos(np.clip(cosines, -1.0, 1.0))
        largest = np.zeros(count)
        is_finite = np.isfinite(angles)
        np.maximum.at(largest, sorted_indices[first[is_finite]], angles[is_finite])
        return largest
