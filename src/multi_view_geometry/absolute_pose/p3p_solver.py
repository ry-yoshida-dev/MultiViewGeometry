from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import RotationVectors
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..point_rays import PointRays
from ..pose import Pose
from ..pose_parameters import PoseParameters
from ..ray_angles import RayAngles
from ..weighted_refinement import WeightedRefinement

_DEGENERACY_TOLERANCE = 1e-10
_IMAGINARY_TOLERANCE = 1e-8
_NEWTON_ITERATIONS = 2


@dataclass(frozen=True)
class P3PSolver(Solver[PointRays, Pose]):
    """
    Absolute pose of a calibrated camera from three rays to known points (Grunert).

    The depths along the three rays follow from a quartic whose real roots give up
    to four poses per sample. Models map world points into the camera frame. Pair
    it with :class:`ReprojectionAngleResidualCalculator`.

    Weighted refinement starts from P3P on well-spread samples and minimizes the
    angles between the observed rays and the rays toward the points, rotating the
    camera about its center.

    Parameters
    ----------
    refinement : WeightedRefinement, optional
        Settings of the weighted refinement.
    """

    refinement: WeightedRefinement = field(default_factory=WeightedRefinement)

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
        """Return 6: three for the rotation and three for the translation."""
        return 6

    @override
    def to_rows(self, data: PointRays) -> Float64Array:
        """Return the rows ``[rays, points]`` with shape (N, 6)."""
        return data.rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """Reject samples whose points are collinear or whose rays coincide."""
        points = samples[..., 3:]
        edges = points[:, 1:] - points[:, :1]
        areas = np.linalg.norm(LinearAlgebra.cross(edges[:, 0], edges[:, 1]), axis=-1)
        scales = np.sum(edges * edges, axis=(-1, -2))
        rays = samples[..., :3]
        separations = np.linalg.norm(
            LinearAlgebra.cross(rays, np.roll(rays, 1, axis=1)), axis=-1
        )
        return np.logical_and(
            np.greater(areas, _DEGENERACY_TOLERANCE * scales),
            np.all(np.greater(separations, _DEGENERACY_TOLERANCE), axis=-1),
        )

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """Solve each sample of three rows (B, 3, 6) for its poses (K, 12)."""
        rays = samples[..., :3]
        points = samples[..., 3:]
        cos_alpha = np.sum(rays[:, 1] * rays[:, 2], axis=-1)
        cos_beta = np.sum(rays[:, 0] * rays[:, 2], axis=-1)
        cos_gamma = np.sum(rays[:, 0] * rays[:, 1], axis=-1)
        a2 = np.sum((points[:, 1] - points[:, 2]) ** 2, axis=-1)
        b2 = np.sum((points[:, 0] - points[:, 2]) ** 2, axis=-1)
        c2 = np.sum((points[:, 0] - points[:, 1]) ** 2, axis=-1)
        coefficients = self._quartic(a2, b2, c2, cos_alpha, cos_beta, cos_gamma)
        roots, is_real = self._real_roots(coefficients)
        difference = (a2 - c2) / b2
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (
                (difference - 1.0)[:, None] * roots**2
                - 2.0 * (difference * cos_beta)[:, None] * roots
                + (1.0 + difference)[:, None]
            ) / (2.0 * (cos_gamma[:, None] - roots * cos_alpha[:, None]))
            first_depths = np.sqrt(
                b2[:, None] / (1.0 + roots**2 - 2.0 * roots * cos_beta[:, None])
            )
        depths = np.stack(
            [first_depths, ratios * first_depths, roots * first_depths], axis=-1
        )
        is_kept = is_real & np.all(np.isfinite(depths), axis=-1)
        is_kept &= np.all(np.greater(depths, 0.0), axis=-1)
        sample_indices, root_indices = np.nonzero(is_kept)
        camera_points = (
            depths[sample_indices, root_indices][..., None] * rays[sample_indices]
        )
        return self._aligned(points[sample_indices], camera_points)

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one pose to weighted rows.

        Returns
        -------
        Float64Array | None
            Parameters with shape (12,), or None when the weighted rows do not
            determine a pose.
        """
        return self.refinement.solve(self, rows, weights, initial)

    @override
    def to_model(self, parameters: Float64Array) -> Pose:
        """Wrap pose parameters (12,) in a :class:`Pose`."""
        return Pose.from_parameters(parameters)

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """Return the ray differences with shape (K, N, 3)."""
        expected = PoseParameters.transformed(parameters, rows[:, 3:])
        return RayAngles.differences(rows[:, :3], expected)

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """
        Rotate the camera about its center by ``steps[:, :3]``, then shift it.

        The translation moves by ``steps[:, 3:]`` in camera coordinates.
        """
        increments = RotationVectors(value=steps[:, :3]).rotation_matrix
        rotations = increments @ PoseParameters.rotations(parameters)
        translations = increments @ PoseParameters.translations(parameters)
        return PoseParameters.pack(rotations, translations + steps[:, 3:])

    @staticmethod
    def _quartic(
        a2: Float64Array,
        b2: Float64Array,
        c2: Float64Array,
        cos_alpha: Float64Array,
        cos_beta: Float64Array,
        cos_gamma: Float64Array,
    ) -> Float64Array:
        difference = (a2 - c2) / b2
        total = (a2 + c2) / b2
        a_ratio = a2 / b2
        c_ratio = c2 / b2
        b_minus_c = (b2 - c2) / b2
        b_minus_a = (b2 - a2) / b2
        alpha2, beta2, gamma2 = cos_alpha**2, cos_beta**2, cos_gamma**2
        degree4 = (difference - 1.0) ** 2 - 4.0 * c_ratio * alpha2
        degree3 = 4.0 * (
            difference * (1.0 - difference) * cos_beta
            - (1.0 - total) * cos_alpha * cos_gamma
            + 2.0 * c_ratio * alpha2 * cos_beta
        )
        degree2 = 2.0 * (
            difference**2
            - 1.0
            + 2.0 * difference**2 * beta2
            + 2.0 * b_minus_c * alpha2
            - 4.0 * total * cos_alpha * cos_beta * cos_gamma
            + 2.0 * b_minus_a * gamma2
        )
        degree1 = 4.0 * (
            -difference * (1.0 + difference) * cos_beta
            + 2.0 * a_ratio * gamma2 * cos_beta
            - (1.0 - total) * cos_alpha * cos_gamma
        )
        degree0 = (1.0 + difference) ** 2 - 4.0 * a_ratio * gamma2
        return np.stack([degree4, degree3, degree2, degree1, degree0], axis=-1)

    @staticmethod
    def _real_roots(coefficients: Float64Array) -> tuple[Float64Array, BoolArray]:
        leading = coefficients[:, :1]
        is_quartic = np.greater(np.abs(leading[:, 0]), 0.0)
        monic = coefficients[:, 1:] / np.where(is_quartic[:, None], leading, 1.0)
        companion = np.zeros((len(coefficients), 4, 4))
        companion[:, 0] = -monic
        companion[:, [1, 2, 3], [0, 1, 2]] = 1.0
        eigenvalues = np.linalg.eigvals(companion)
        is_real = np.less_equal(
            np.abs(eigenvalues.imag),
            _IMAGINARY_TOLERANCE * np.maximum(1.0, np.abs(eigenvalues.real)),
        )
        roots = eigenvalues.real
        powers = np.arange(4, -1, -1)
        for _ in range(_NEWTON_ITERATIONS):
            values = np.sum(coefficients[:, None] * roots[..., None] ** powers, -1)
            slopes = np.sum(
                (coefficients[:, :4] * powers[:4])[:, None]
                * roots[..., None] ** powers[1:],
                axis=-1,
            )
            is_steep = np.greater(np.abs(slopes), 0.0)
            roots = roots - np.where(
                is_steep, values / np.where(is_steep, slopes, 1.0), 0.0
            )
        return (roots, is_real & is_quartic[:, None])

    @staticmethod
    def _aligned(world: Float64Array, camera: Float64Array) -> Float64Array:
        world_centroids = np.mean(world, axis=-2, keepdims=True)
        camera_centroids = np.mean(camera, axis=-2, keepdims=True)
        covariances = np.swapaxes(world - world_centroids, -1, -2) @ (
            camera - camera_centroids
        )
        left, _, right = LinearAlgebra.svd(covariances)
        signs = np.sign(
            LinearAlgebra.determinants(
                np.swapaxes(right, -1, -2) @ np.swapaxes(left, -1, -2)
            )
        )
        corrections = np.ones((len(world), 3))
        corrections[:, 2] = signs
        rotations = np.swapaxes(right, -1, -2) @ (
            corrections[..., None] * np.swapaxes(left, -1, -2)
        )
        translations = camera_centroids[:, 0] - np.squeeze(
            rotations @ world_centroids[:, 0, :, None], -1
        )
        return PoseParameters.pack(rotations, translations)
