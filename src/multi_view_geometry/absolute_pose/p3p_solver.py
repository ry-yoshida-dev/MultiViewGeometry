from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
from array_type import BoolArray, Float64Array
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..point_rays import PointRays
from ..pose import Pose
from ..pose_parameters import PoseParameters
from ..ray_angles import RayAngles
from ..refinement import Linearization, WeightedModelRefiner
from .law_of_cosines import LawOfCosines
from .p3p_method import P3PMethod
from .sample_triangles import SampleTriangles
from .three_point_aligner import ThreePointAligner
from .triangle_depth_solver import TriangleDepthSolver
from .triangle_depth_solvers import (
    GrunertTriangleDepthSolver,
    LambdaTwistTriangleDepthSolver,
)

_DEGENERACY_TOLERANCE = 1e-10
_RESIDUAL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class P3PSolver(Solver[PointRays, Pose]):
    """
    Absolute pose of a calibrated camera from three rays to known points.

    The depths of the three points along their rays solve three law-of-cosines
    equations, giving up to four poses per sample. Candidate depths from the chosen
    method are refined by Newton's method on those equations, written with chords
    between the rays so that narrow fields of view and distant scenes keep their
    precision, and kept only if they then satisfy them. The rotation follows from
    the depths without a singular value decomposition. Models map world points
    into the camera frame. Pair it with :class:`ReprojectionAngleResidualCalculator`.

    Weighted refinement starts from the current estimate and from P3P on
    well-spread samples, and minimizes the angles between the observed rays and the
    rays toward the points by Levenberg-Marquardt with analytic derivatives,
    rotating the camera about its center.

    Parameters
    ----------
    refinement : WeightedModelRefiner, optional
        Settings of the weighted refinement.
    method : P3PMethod, default P3PMethod.LAMBDA_TWIST
        How candidate depths are found.
    depth_iterations : int, default 5
        Newton steps on the depths of each candidate.

    Raises
    ------
    ValueError
        If the number of depth iterations is negative.
    """

    refinement: WeightedModelRefiner = field(default_factory=WeightedModelRefiner)
    method: P3PMethod = P3PMethod.LAMBDA_TWIST
    depth_iterations: int = 5

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.depth_iterations < 0:
            raise ValueError(
                "Invalid depth iterations: must not be negative, got "
                + f"{self.depth_iterations}."
            )

    @property
    @override
    def sample_size(self) -> int:
        """Return 3."""
        return 3

    @property
    @override
    def data_dimension(self) -> int:
        """Return 6: one row holds a ray and its point."""
        return 6

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return 6, the dimension of the model.

        Three for the rotation and three for the translation.
        """
        return 6

    @property
    def depth_solver(self) -> TriangleDepthSolver:
        """Return the implementation of :attr:`method`."""
        match self.method:
            case P3PMethod.LAMBDA_TWIST:
                return LambdaTwistTriangleDepthSolver()
            case P3PMethod.GRUNERT:
                return GrunertTriangleDepthSolver()

    @override
    def to_rows(self, data: PointRays) -> Float64Array:
        """Return the rows ``[rays, points]`` with shape (N, 6)."""
        return data.rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """Reject samples whose points are collinear or whose rays coincide."""
        points = samples[..., 3:]
        edges = points[:, 1:] - points[:, :1]
        normals = LinearAlgebra.cross(edges[:, 0], edges[:, 1])
        areas = LinearAlgebra.norms(normals)
        scales = np.sum(edges * edges, axis=(-1, -2))
        rays = samples[..., :3]
        separations = LinearAlgebra.norms(
            LinearAlgebra.cross(rays, np.roll(rays, 1, axis=1))
        )
        return np.logical_and(
            np.greater(areas, _DEGENERACY_TOLERANCE * scales),
            np.all(np.greater(separations, _DEGENERACY_TOLERANCE), axis=-1),
        )

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """Solve each sample of three rows (B, 3, 6) for its poses (K, 12)."""
        triangles = SampleTriangles.from_samples(samples)
        chords = triangles.chords[:, np.newaxis]
        squared_sides = triangles.squared_sides[:, np.newaxis]
        depths = LawOfCosines.refined(
            self.depth_solver.depths(triangles),
            chords,
            squared_sides,
            self.depth_iterations,
        )
        residuals = LawOfCosines.residuals(depths, chords, squared_sides)
        scales = np.max(squared_sides, axis=-1)
        is_kept = np.all(np.greater(depths, 0.0), axis=-1)
        is_kept &= np.all(np.isfinite(depths), axis=-1)
        is_kept &= np.less_equal(
            np.max(np.abs(residuals), axis=-1), _RESIDUAL_TOLERANCE * scales
        )
        sample_indices, root_indices = np.nonzero(is_kept)
        return ThreePointAligner.poses(
            triangles.rays[sample_indices],
            triangles.points[sample_indices],
            depths[sample_indices, root_indices],
        )

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one pose to weighted rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (N, 6).
        weights : Float64Array
            Non-negative weight of each row, with shape (N,).
        initial : Float64Array, optional
            Current estimate with shape (12,), the first starting pose.

        Returns
        -------
        Float64Array | None
            Parameters with shape (12,), or None when the weighted rows do not
            determine a pose, such as points on a line, about which the camera
            could turn.
        """
        if self._is_collinear(rows[np.greater(weights, 0.0), 3:]):
            return None
        return self.refinement.solve(self, rows, weights, initial)

    @override
    def to_model(self, parameters: Float64Array) -> Pose:
        """Wrap pose parameters (12,) in a :class:`Pose`."""
        return Pose.from_parameters(parameters)

    @staticmethod
    def _is_collinear(points: Float64Array) -> bool:
        # Whether points (N, 3) lie on a line up to the rounding of their coordinates.
        if len(points) < 2:
            return True
        values = np.linalg.svd(points - np.mean(points, axis=0), compute_uv=False)
        rounding = np.finfo(np.float64).eps * float(np.linalg.norm(points))
        limit = max(_DEGENERACY_TOLERANCE * float(np.max(values)), rounding)
        return int(np.count_nonzero(np.greater(values, limit))) < 2

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """Return the ray differences with shape (K, N, 3)."""
        expected: Float64Array = PoseParameters.transformed(parameters, rows[:, 3:])
        return RayAngles.differences(rows[:, :3], expected)

    def linearize(self, parameters: Float64Array, rows: Float64Array) -> Linearization:
        """
        Return the ray differences (N, 3) of one pose (12,) and their Jacobians.

        The Jacobians (N, 3, 6) are taken in the coordinates of :meth:`retract`. A
        step moves a camera point ``p`` to ``exp(w) p + s``, and the unit vector
        ``u = p / |p|`` by ``-[u]x w + (I - u u^T) s / |p|``.
        """
        expected = cast(
            Float64Array,
            PoseParameters.transformed(parameters[np.newaxis], rows[:, 3:])[0],
        )
        lengths = LinearAlgebra.norms(expected)
        with np.errstate(divide="ignore", invalid="ignore"):
            units: Float64Array = expected / lengths[:, np.newaxis]
        jacobians = np.empty((len(rows), 3, 6))
        jacobians[:, :, :3] = -LinearAlgebra.cross_matrices(units)
        jacobians[:, :, 3:] = LinearAlgebra.tangent_projectors(units, lengths)
        return Linearization(residuals=units - rows[:, :3], jacobians=jacobians)

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """
        Rotate the camera about its center by ``steps[:, :3]``, then shift it.

        The translation moves by ``steps[:, 3:]`` in camera coordinates.
        """
        increments = PoseParameters.exponentials(steps[:, :3])
        rotations = increments @ PoseParameters.rotations(parameters)
        translations = increments @ PoseParameters.translations(parameters)
        return PoseParameters.pack(rotations, translations + steps[:, 3:])
