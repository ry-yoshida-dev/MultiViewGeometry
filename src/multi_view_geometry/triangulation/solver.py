from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..ray_angles import RayAngles
from ..refinement import Linearization, WeightedModelRefiner
from ..view_rays import ViewRays
from .method import TriangulationMethod
from .ray_groups import RayGroups
from .ray_pair_triangulator import RayPairTriangulator
from .ray_triangulator import RayTriangulator

_PARALLEL_TOLERANCE = 1e-12


@dataclass(frozen=True)
class TriangulationSolver(Solver[ViewRays, Float64Array]):
    """
    One point from the rays of several views, robust to wrong observations.

    A minimal sample of two rays is triangulated in closed form by the chosen
    method, if the point lies in front of both. Models are points with shape (3,).
    Pair it with :class:`TriangulationResidualCalculator`. For many points without
    outliers, :class:`RayTriangulator` is faster.

    Weighted refinement starts from the current estimate, from the weighted
    least-squares intersection of all rays, and from well-spread pairs, and
    minimizes the angles between the rays and the directions to the point by
    Levenberg-Marquardt with analytic derivatives, which reaches the optimal
    angular point whatever the method.

    Parameters
    ----------
    refinement : WeightedModelRefiner, optional
        Settings of the weighted refinement.
    method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        The triangulation method of minimal samples.
    """

    refinement: WeightedModelRefiner = field(default_factory=WeightedModelRefiner)
    method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR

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
        """Return 3, the dimension of the model: the coordinates of the point."""
        return 3

    @override
    def to_rows(self, data: ViewRays) -> Float64Array:
        """Return the rows ``[centers, directions]`` with shape (N, 6)."""
        return data.rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """Reject pairs of parallel rays."""
        crossed = LinearAlgebra.cross(samples[:, 0, 3:], samples[:, 1, 3:])
        return np.greater(LinearAlgebra.dot(crossed, crossed), _PARALLEL_TOLERANCE)

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """Intersect each pair of rays (B, 2, 6), returning points (K, 3)."""
        points, is_valid = RayPairTriangulator.points(
            samples[:, 0, :3],
            samples[:, 0, 3:],
            samples[:, 1, :3],
            samples[:, 1, 3:],
            self.method,
        )
        return points[is_valid]

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one point to weighted rays.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (N, 6).
        weights : Float64Array
            Non-negative weight of each row, with shape (N,).
        initial : Float64Array, optional
            Current estimate with shape (3,), the first starting point.

        Returns
        -------
        Float64Array | None
            The point with shape (3,), or None when the weighted rays do not
            determine it.
        """
        is_used = np.greater(weights, 0.0)
        candidates = None
        if int(np.count_nonzero(is_used)) >= self.sample_size:
            points, is_determined = RayTriangulator(
                method=TriangulationMethod.MIDPOINT
            ).intersect(
                rows[is_used, :3],
                rows[is_used, 3:],
                weights[is_used],
                RayGroups.single(int(np.count_nonzero(is_used))),
            )
            candidates = points[is_determined]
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

    def linearize(self, parameters: Float64Array, rows: Float64Array) -> Linearization:
        """
        Return the ray differences (N, 3) of one point (3,) and their Jacobians.

        The Jacobians (N, 3, 3) are ``(I - u u^T) / |x - c|`` for ``u = unit(x - c)``.
        """
        expected = parameters - rows[:, :3]
        lengths = LinearAlgebra.norms(expected)
        with np.errstate(divide="ignore", invalid="ignore"):
            units = expected / lengths[:, np.newaxis]
        return Linearization(
            residuals=units - rows[:, 3:],
            jacobians=LinearAlgebra.tangent_projectors(units, lengths),
        )

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """Move the point by ``steps`` (S, 3)."""
        return parameters + steps
