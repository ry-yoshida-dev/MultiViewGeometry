from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array, IntegerArray
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..pose import Pose
from ..pose_parameters import PoseParameters
from ..ray_pairs import RayPairs
from ..weighted_refinement import WeightedRefinement
from .epipolar_residual_calculator import EpipolarResidualCalculator
from .essential_matrices import EssentialMatrices

_LINEAR_SAMPLE_SIZE = 8


@dataclass(frozen=True)
class RelativePoseSolver(Solver[RayPairs, Pose], ABC):
    """
    Relative pose of two calibrated cameras from corresponding rays.

    Models are poses mapping the first camera's frame into the second's, with a
    unit translation. Each essential matrix is split into the pose that puts the
    rays in front of both cameras. Pair it with :class:`EpipolarResidualCalculator`.

    Weighted refinement starts from the minimal solver on well-spread samples and
    from the linear eight-point solution, and minimizes the Sampson distances.

    Parameters
    ----------
    refinement : WeightedRefinement, optional
        Settings of the weighted refinement.
    """

    refinement: WeightedRefinement = field(default_factory=WeightedRefinement)

    @property
    @override
    def data_dimension(self) -> int:
        """Return 6: one row holds the two rays."""
        return 6

    @property
    def degrees_of_freedom(self) -> int:
        """Return 5: three for the rotation and two for the translation direction."""
        return 5

    @override
    def to_rows(self, data: RayPairs) -> Float64Array:
        """Return the rows ``[first, second]`` with shape (N, 6)."""
        return data.rows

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
        is_used = np.greater(weights, 0.0)
        candidates = None
        if int(np.count_nonzero(is_used)) >= _LINEAR_SAMPLE_SIZE:
            candidates = self.linear_poses(
                rows[np.newaxis, is_used], weights[np.newaxis, is_used]
            )
        return self.refinement.solve(self, rows, weights, initial, candidates)

    @override
    def to_model(self, parameters: Float64Array) -> Pose:
        """Wrap pose parameters (12,) in a :class:`Pose`."""
        return Pose.from_parameters(parameters)

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """Return the signed Sampson distances with shape (K, N, 1)."""
        return EpipolarResidualCalculator.signed(parameters, rows)[..., np.newaxis]

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """
        Rotate the pose by ``steps[:, :3]`` and tilt its translation by ``steps[:, 3:]``.
        """
        rotations = PoseParameters.rotated(parameters, steps[:, :3])
        translation = PoseParameters.translations(parameters)
        axis = int(np.argmin(np.abs(translation)))
        helper = np.eye(3)[axis : axis + 1].ravel()
        first_tangent = LinearAlgebra.cross(translation, helper)
        first_tangent /= np.linalg.norm(first_tangent)
        second_tangent = LinearAlgebra.cross(translation, first_tangent)
        tangents = np.stack([first_tangent, second_tangent])
        translations = translation + steps[:, 3:] @ tangents
        translations /= np.linalg.norm(translations, axis=-1, keepdims=True)
        return PoseParameters.pack(rotations, translations)

    def linear_poses(
        self, samples: Float64Array, weights: Float64Array
    ) -> Float64Array:
        """
        Solve the eight-point method by weighted least squares.

        Parameters
        ----------
        samples : Float64Array
            Rows with shape (B, M, 6), M at least eight.
        weights : Float64Array
            Weight of each row, with shape (B, M).

        Returns
        -------
        Float64Array
            Poses with shape (B, 12), each split with the most weight in front.
        """
        first = samples[..., :3]
        second = samples[..., 3:]
        constraints = EssentialMatrices.constraint_rows(first, second)
        weighted = constraints * np.sqrt(weights)[..., np.newaxis]
        # Fewer than nine rows need the full basis to reach the null vector.
        is_full = LinearAlgebra.leading_shape(weighted, 1)[-1] < 9
        _, _, right = LinearAlgebra.svd(weighted, is_full)
        matrices = EssentialMatrices.nearest(right[:, -1].reshape(-1, 3, 3))
        rotations, translations, _ = EssentialMatrices.best_decompositions(
            matrices, first, second, weights
        )
        return PoseParameters.pack(rotations, translations)

    @staticmethod
    def poses_in_front(
        matrices: Float64Array, samples: Float64Array, sample_indices: IntegerArray
    ) -> Float64Array:
        """
        Split essential matrices into poses that put every sample ray in front.

        Parameters
        ----------
        matrices : Float64Array
            Essential matrices with shape (K, 3, 3).
        samples : Float64Array
            Minimal samples with shape (B, m, 6).
        sample_indices : IntegerArray
            Sample of each matrix, with shape (K,).

        Returns
        -------
        Float64Array
            Poses with shape (K', 12), K' at most K.
        """
        first = samples[sample_indices, :, :3]
        second = samples[sample_indices, :, 3:]
        rotations, translations, fractions = EssentialMatrices.best_decompositions(
            matrices, first, second, np.ones(first.shape[:-1])
        )
        is_kept = np.equal(fractions, 1.0)
        return PoseParameters.pack(rotations[is_kept], translations[is_kept])
