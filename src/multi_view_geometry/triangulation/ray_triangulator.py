from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, Float64Array, IntegerArray

from ..linear_algebra import LinearAlgebra
from ..view_rays import ViewRays
from .method import TriangulationMethod
from .ray_groups import RayGroups
from .triangulated_points import TriangulatedPoints

# Upper-triangle entries (0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2) of 3 x 3.
_ROWS = [0, 0, 0, 1, 1, 2]
_COLUMNS = [0, 1, 2, 1, 2, 2]
_FULL = [[0, 1, 2], [1, 3, 4], [2, 4, 5]]
_IDENTITY = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])


@dataclass(frozen=True)
class RayTriangulator:
    """
    Intersect the rays of many points at once.

    Every point is computed by the chosen method from all of its rays, with every
    step a batched array operation over all points: per-point sums of 3 x 3 normal
    equations and closed-form symmetric solves. It is the vectorized counterpart of
    :class:`TriangulationSolver` for rays without outliers, such as the tracks of a
    reconstruction before bundle adjustment.

    Parameters
    ----------
    method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        The triangulation method.
    iterations : int, default 3
        Re-weightings of the inverse-depth-weighted midpoint, or Gauss-Newton steps
        on the angular errors after one re-weighting. Unused by the midpoint.
    condition_limit : float, default 1e12
        Largest condition number of the normal matrix of a point's rays, the
        squared ratio of its spread along and across the rays; points above it are
        undetermined.

    Raises
    ------
    ValueError
        If the number of iterations is negative or the condition limit is not
        greater than 1.
    """

    method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    iterations: int = 3
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.iterations < 0:
            raise ValueError(
                f"Invalid iterations: must not be negative, got {self.iterations}."
            )
        if not (np.isfinite(self.condition_limit) and self.condition_limit > 1.0):
            raise ValueError(
                f"Invalid condition limit: must be finite and greater than 1, got {self.condition_limit}."
            )

    def triangulate(
        self,
        rays: ViewRays,
        point_indices: npt.ArrayLike,
        point_count: int | None = None,
        weights: npt.ArrayLike | None = None,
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
        weights : array_like, optional
            Positive weight of each ray, with shape (O,), such as its inverse
            angular variance. Defaults to equal weights.

        Returns
        -------
        TriangulatedPoints
            Points, triangulation angles, and validity, with M entries.

        Raises
        ------
        ValueError
            If the indices do not have shape (O,), are not non-negative integers,
            or reach the point count, or if the weights do not have shape (O,) or
            are not positive and finite.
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
        ray_weights = np.ones(rays.count)
        if weights is not None:
            ray_weights = np.asarray(weights, dtype=np.float64)
            if ray_weights.shape != (rays.count,):
                raise ValueError(
                    f"Invalid weights: must have shape ({rays.count},), got shape {ray_weights.shape}."
                )
            if not (np.all(np.isfinite(ray_weights)) and np.all(ray_weights > 0.0)):
                raise ValueError("Invalid weights: must be positive and finite.")
        groups = RayGroups.of(indices, count)
        points, is_determined = self.intersect(
            rays.centers, rays.directions, ray_weights, groups
        )
        offsets = points[indices] - rays.centers
        depths = LinearAlgebra.dot(offsets, rays.directions)
        is_behind = np.zeros(count, dtype=np.bool_)
        is_behind[indices[np.less_equal(depths, 0.0)]] = True
        with np.errstate(divide="ignore", invalid="ignore"):
            units = offsets / LinearAlgebra.norms(offsets)[:, np.newaxis]
        return TriangulatedPoints(
            points=points,
            triangulation_angles=groups.largest_angles(units),
            is_valid=np.logical_and(is_determined, np.logical_not(is_behind)),
        )

    def intersect(
        self,
        centers: Float64Array,
        directions: Float64Array,
        weights: Float64Array,
        groups: RayGroups,
    ) -> tuple[Float64Array, BoolArray]:
        """
        Intersect grouped rays given as arrays, without validating them.

        Parameters
        ----------
        centers : Float64Array
            Ray origins with shape (O, 3).
        directions : Float64Array
            Unit ray directions with shape (O, 3).
        weights : Float64Array
            Positive weight of each ray, with shape (O,).
        groups : RayGroups
            The point of each ray.

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Points with shape (M, 3), NaN where undetermined, and whether each is
            determined, (M,).
        """
        outer = directions[:, _ROWS] * directions[:, _COLUMNS]
        projectors = _IDENTITY - outer
        normals = groups.sums(projectors)[:, _FULL]
        eigenvalues = np.linalg.eigvalsh(normals)
        is_determined = np.greater(
            eigenvalues[:, 0] * self.condition_limit, eigenvalues[:, 2]
        )
        is_determined &= np.greater(eigenvalues[:, 0], 0.0)
        points = self._weighted_least_squares(
            centers, directions, weights, groups, is_determined
        )
        ray_points = groups.group_indices
        if self.method.is_iterative:
            passes = (
                self.iterations
                if self.method is TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT
                else min(self.iterations, 1)
            )
            for _ in range(passes):
                distances = self._distances(points[ray_points] - centers)
                points = self._weighted_least_squares(
                    centers, directions, weights / distances, groups, is_determined
                )
        if self.method is TriangulationMethod.OPTIMAL_ANGULAR:
            for _ in range(self.iterations):
                points = self._gauss_newton_step(
                    points,
                    centers,
                    directions,
                    weights,
                    groups,
                    ray_points,
                    is_determined,
                )
        points[~is_determined] = np.nan
        return (points, is_determined)

    @staticmethod
    def _weighted_least_squares(
        centers: Float64Array,
        directions: Float64Array,
        weights: Float64Array,
        groups: RayGroups,
        is_determined: BoolArray,
    ) -> Float64Array:
        # Minimize the weighted squared distances to the rays: the sums of
        # w (I - f f^T) and of w (I - f f^T) c.
        along = LinearAlgebra.dot(directions, centers)
        targets = weights[:, np.newaxis] * (centers - along[:, np.newaxis] * directions)
        outer = directions[:, _ROWS] * directions[:, _COLUMNS]
        projectors = weights[:, np.newaxis] * (_IDENTITY - outer)
        sums = groups.sums(np.concatenate([projectors, targets], axis=1))
        return RayTriangulator._solved(sums, is_determined)

    @staticmethod
    def _gauss_newton_step(
        points: Float64Array,
        centers: Float64Array,
        directions: Float64Array,
        weights: Float64Array,
        groups: RayGroups,
        ray_points: IntegerArray,
        is_determined: BoolArray,
    ) -> Float64Array:
        # One step on the chord residuals u - f with u = unit(x - c): the Jacobian
        # (I - u u^T) / |x - c| gives the normal matrix sum w (I - u u^T) / |x - c|^2
        # and the gradient -sum w (f - (u . f) u) / |x - c|.
        offsets = points[ray_points] - centers
        distances = RayTriangulator._distances(offsets)
        units = offsets / distances[:, np.newaxis]
        scaled = weights / distances
        outer = units[:, _ROWS] * units[:, _COLUMNS]
        normal_terms = (scaled / distances)[:, np.newaxis] * (_IDENTITY - outer)
        alignment = LinearAlgebra.dot(units, directions)
        gradient_terms = scaled[:, np.newaxis] * (
            directions - alignment[:, np.newaxis] * units
        )
        sums = groups.sums(np.concatenate([normal_terms, gradient_terms], axis=1))
        steps = RayTriangulator._solved(sums, is_determined)
        return points + np.where(np.isfinite(steps), steps, 0.0)

    @staticmethod
    def _distances(offsets: Float64Array) -> Float64Array:
        # Distances from the centers to the points; a ray starting at its point, or
        # one of an undetermined point, gets an infinite distance and no weight.
        distances = LinearAlgebra.norms(offsets)
        return np.where(np.greater(distances, 0.0), distances, np.inf)

    @staticmethod
    def _solved(sums: Float64Array, is_determined: BoolArray) -> Float64Array:
        # Solve the summed symmetric systems [upper triangle (6), right side (3)].
        matrices = sums[:, :6][:, _FULL]
        safe = np.where(is_determined[:, np.newaxis, np.newaxis], matrices, np.eye(3))
        solutions, _ = LinearAlgebra.symmetric_solve(safe, sums[:, 6:])
        return solutions
