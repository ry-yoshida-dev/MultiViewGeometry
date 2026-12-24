from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
from array_type import Float64Array, IntegerArray
from sample_consensus import Solver

from ..linear_algebra import LinearAlgebra
from ..pose import Pose
from ..pose_parameters import PoseParameters
from ..ray_pairs import RayPairs
from ..refinement import Linearization, WeightedRefinement
from .epipolar_distance import EpipolarDistance
from .epipolar_terms import EpipolarTerms
from .essential_matrices import EssentialMatrices

_LINEAR_SAMPLE_SIZE = 8
_CONSTRAINT_SIZE = 9


@dataclass(frozen=True)
class RelativePoseSolver(Solver[RayPairs, Pose], ABC):
    """
    Relative pose of two calibrated cameras from corresponding rays.

    Models are poses mapping the first camera's frame into the second's, with a
    unit translation. Each essential matrix is split into the pose that puts the
    rays in front of both cameras. Pair it with :class:`EpipolarResidualCalculator`.

    Weighted refinement starts from the current estimate, from the linear
    eight-point solution, and from the minimal solver on well-spread samples, and
    minimizes the epipolar distances by Levenberg-Marquardt with analytic
    derivatives on the manifold of poses.

    Parameters
    ----------
    refinement : WeightedRefinement, optional
        Settings of the weighted refinement.
    distance : EpipolarDistance, default EpipolarDistance.ANGULAR
        Epipolar distance minimized by the weighted refinement.
    """

    refinement: WeightedRefinement = field(default_factory=WeightedRefinement)
    distance: EpipolarDistance = EpipolarDistance.ANGULAR

    @property
    @override
    def data_dimension(self) -> int:
        """Return 6: one row holds the two rays."""
        return 6

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return 5, the dimension of the model.

        Three for the rotation and two for the translation direction.
        """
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
        """Return the signed epipolar distances with shape (K, N, 1)."""
        terms = EpipolarTerms.of(parameters, rows)
        return terms.distances(self.distance)[..., np.newaxis]

    def linearize(self, parameters: Float64Array, rows: Float64Array) -> Linearization:
        """
        Return the signed epipolar distances (N, 1) of one pose (12,) and their Jacobians.

        The Jacobians (N, 1, 5) are taken in the coordinates of :meth:`retract`.
        """
        tangents = self._tangents(PoseParameters.translations(parameters))
        terms, error_derivatives, trace_derivatives = EpipolarTerms.with_derivatives(
            parameters, rows, tangents
        )
        by_error, by_trace = terms.partials(self.distance)
        jacobians = (
            by_error[0, :, np.newaxis] * error_derivatives
            + by_trace[0, :, np.newaxis] * trace_derivatives
        )
        return Linearization(
            residuals=terms.distances(self.distance)[0, :, np.newaxis],
            jacobians=jacobians[:, np.newaxis, :],
        )

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """
        Rotate the pose by ``steps[:, :3]`` and tilt its translation by ``steps[:, 3:]``.
        """
        rotations = PoseParameters.rotated(parameters, steps[:, :3])
        translation = PoseParameters.translations(parameters)
        translations = translation + steps[:, 3:] @ self._tangents(translation).T
        translations /= LinearAlgebra.norms(translations)[:, np.newaxis]
        return PoseParameters.pack(rotations, translations)

    def linear_poses(
        self, samples: Float64Array, weights: Float64Array
    ) -> Float64Array:
        """
        Solve the eight-point method by weighted least squares.

        The null vector of the weighted constraints comes from a QR decomposition:
        of the transposed constraints when there are fewer than nine, and otherwise
        of the constraints themselves, followed by the singular value decomposition
        of the 9 x 9 triangular factor. The resulting matrix is projected onto the
        essential matrices and split by one shared decomposition.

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
        return self._linear_solutions(samples, weights)[0]

    def _linear_solutions(
        self, samples: Float64Array, weights: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        # The poses of :meth:`linear_poses` and the fraction of the weight that each
        # puts in front of both cameras.
        first = samples[..., :3]
        second = samples[..., 3:]
        constraints = EssentialMatrices.constraint_rows(first, second)
        if samples.shape[-2] < _CONSTRAINT_SIZE:
            # Eight rows have one null vector whatever their weights.
            orthogonal, _ = np.linalg.qr(
                np.swapaxes(constraints, -1, -2), mode="complete"
            )
            null_vectors = orthogonal[..., -1]
        else:
            weighted = constraints * np.sqrt(weights)[..., np.newaxis]
            triangular = np.linalg.qr(weighted, mode="r")
            _, _, right = LinearAlgebra.svd(triangular)
            null_vectors = right[..., -1, :]
        rotations, translations, fractions = EssentialMatrices.best_decompositions(
            null_vectors.reshape(-1, 3, 3), first, second, weights
        )
        return (PoseParameters.pack(rotations, translations), fractions)

    @staticmethod
    def poses_in_front(
        matrices: Float64Array, samples: Float64Array, sample_indices: IntegerArray
    ) -> Float64Array:
        """
        Split exact essential matrices into poses that put every sample ray in front.

        The first correspondence of each sample chooses the pose among the four
        decompositions; the others only confirm it.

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
        rotations, translations = EssentialMatrices.front_poses(
            matrices, first[:, 0], second[:, 0]
        )
        is_front = EssentialMatrices.in_front(rotations, translations, first, second)
        is_kept = np.all(np.equal(is_front, 1.0), axis=-1)
        return PoseParameters.pack(rotations[is_kept], translations[is_kept])

    @staticmethod
    def _tangents(translation: Float64Array) -> Float64Array:
        # An orthonormal basis (3, 2) of the plane normal to a unit translation.
        axis = int(np.argmin(np.abs(translation)))
        basis = cast(Float64Array, np.eye(3)[axis])
        first = LinearAlgebra.cross(translation, basis)
        first /= LinearAlgebra.norms(first)
        second = LinearAlgebra.cross(translation, first)
        return np.stack([first, second], axis=-1)
