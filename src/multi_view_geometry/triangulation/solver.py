from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..ray_angles import RayAngles
from ..ray_depths import RayDepths
from ..view_rays import ViewRays
from ..weighted_refinement import WeightedRefinement

_PARALLEL_TOLERANCE = 1e-12


@dataclass(frozen=True)
class TriangulationSolver(Solver[ViewRays, Float64Array]):
    """
    One point from the rays of several views, robust to wrong observations.

    A minimal sample of two rays gives the midpoint of their closest points, if it
    lies in front of both. Models are points with shape (3,). Pair it with
    :class:`TriangulationResidualCalculator`. For many points without outliers,
    :class:`RayTriangulator` is faster.

    Weighted refinement starts from the weighted least-squares intersection and
    from well-spread pairs, and minimizes the angles between the rays and the
    directions to the point.

    Parameters
    ----------
    refinement : WeightedRefinement, optional
        Settings of the weighted refinement.
    """

    refinement: WeightedRefinement = field(default_factory=WeightedRefinement)

    @property
    @override
    def sample_size(self) -> int:
        """Return 2."""
        return 2

    @property
    @override
    def data_dimension(self) -> int:
        """Return 6: one row holds a center and a direction."""
        return 6

    @property
    def degrees_of_freedom(self) -> int:
        """Return 3, the coordinates of the point."""
        return 3

    @override
    def to_rows(self, data: ViewRays) -> Float64Array:
        """Return the rows ``[centers, directions]`` with shape (N, 6)."""
        return data.rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """Reject pairs of parallel rays."""
        crossed = LinearAlgebra.cross(samples[:, 0, 3:], samples[:, 1, 3:])
        return np.greater(np.sum(crossed * crossed, axis=-1), _PARALLEL_TOLERANCE)

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """Intersect each pair of rays (B, 2, 6), returning points (K, 3)."""
        first_depths, second_depths = RayDepths.closest(
            samples[:, 0, :3], samples[:, 0, 3:], samples[:, 1, :3], samples[:, 1, 3:]
        )
        is_front = np.logical_and(
            np.greater(first_depths, 0.0), np.greater(second_depths, 0.0)
        )
        first = samples[:, 0, :3] + first_depths[:, None] * samples[:, 0, 3:]
        second = samples[:, 1, :3] + second_depths[:, None] * samples[:, 1, 3:]
        return ((first + second) / 2.0)[is_front]

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one point to weighted rays.

        Returns
        -------
        Float64Array | None
            The point with shape (3,), or None when the weighted rays do not
            determine it.
        """
        projectors = np.eye(3) - rows[:, 3:, None] * rows[:, None, 3:]
        weighted = projectors * weights[:, None, None]
        normal = np.sum(weighted, axis=0)
        candidates = None
        if LinearAlgebra.condition_numbers(normal) < 1e12:
            target = np.sum(weighted @ rows[:, :3, None], axis=0)
            candidates = np.linalg.solve(normal, target).reshape(1, 3)
        return self.refinement.solve(self, rows, weights, initial, candidates)

    @override
    def to_model(self, parameters: Float64Array) -> Float64Array:
        """Return a copy of the point (3,)."""
        return parameters.copy()

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """Return the ray differences with shape (K, N, 3)."""
        expected = parameters[:, None, :] - rows[:, :3]
        return RayAngles.differences(rows[:, 3:], expected)

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """Move the point by ``steps`` (S, 3)."""
        return parameters + steps
