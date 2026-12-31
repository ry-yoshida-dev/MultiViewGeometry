from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from sample_consensus import Solver

from ..ray_pairs import RayPairs
from ..ray_whitener import RayWhitener
from ..refinement import Linearization, WeightedModelRefiner
from .algebra import HomographyAlgebra
from .distance import HomographyDistance
from .matrix import RayHomography
from .transfer import HomographyTransfer

# Second smallest over largest singular value of the whitened linear system: rounding
# leaves about 1e-11 where it vanishes, and rays in general position above 1e-2.
_RANK_TOLERANCE = 1e-10
_DEGENERACY_TOLERANCE = 1e-10
_PARAMETER_COUNT = 9


@dataclass(frozen=True)
class HomographySolver(Solver[RayPairs, RayHomography]):
    """
    Homography between the rays of two cameras, for planar scenes and pure rotations.

    A minimal sample of four ray pairs gives one homography in closed form, by the
    projective bases of the two views; samples with three rays in a plane, three
    collinear image points, are screened out, and a homography that maps a ray of
    the sample behind the second camera is dropped. Models are oriented
    homographies ``H.ravel()`` of unit norm with shape (9,). Rays of any direction
    work, including those beyond 90 degrees from the optical axis. Pair it with
    :class:`HomographyResidualCalculator`, and split the result with
    :class:`HomographyPoseExtractor`.

    Weighted refinement starts from the current estimate, from the weighted linear
    solution of all rows, and from minimal samples, and minimizes the chosen
    distance by Levenberg-Marquardt with analytic derivatives on the sphere of
    unit matrices. The linear solution keeps all three components of ``f2 x H f1``
    of every pair and whitens the rays of each view first, the generalization of
    Hartley's normalization to the sphere.

    Parameters
    ----------
    refinement : WeightedModelRefiner, optional
        Settings of the weighted refinement.
    distance : HomographyDistance, default HomographyDistance.SAMPSON
        Distance minimized by the weighted refinement.
    """

    refinement: WeightedModelRefiner = field(default_factory=WeightedModelRefiner)
    distance: HomographyDistance = HomographyDistance.SAMPSON

    @property
    @override
    def sample_size(self) -> int:
        """Return 4."""
        return 4

    @property
    @override
    def data_dimension(self) -> int:
        """Return 6: one row holds the two rays."""
        return 6

    @property
    def degrees_of_freedom(self) -> int:
        """Return 8, the dimension of the model: a 3 x 3 matrix up to scale."""
        return 8

    @override
    def to_rows(self, data: RayPairs) -> Float64Array:
        """Return the rows ``[first, second]`` with shape (N, 6)."""
        return data.rows

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """Reject samples with three rays of either view in a plane through its center."""
        return np.logical_and(
            np.greater(
                HomographyAlgebra.spreads(samples[..., :3]), _DEGENERACY_TOLERANCE
            ),
            np.greater(
                HomographyAlgebra.spreads(samples[..., 3:]), _DEGENERACY_TOLERANCE
            ),
        )

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Solve each sample of four rows (B, 4, 6) for its homography, returning (K, 9).

        Samples whose homography would map a ray onto the opposite of its second
        ray, or that are degenerate, give none.
        """
        matrices, is_consistent = HomographyAlgebra.four_point(
            samples[..., :3], samples[..., 3:]
        )
        return matrices[is_consistent].reshape(-1, _PARAMETER_COUNT)

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one homography to weighted rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (N, 6).
        weights : Float64Array
            Non-negative weight of each row, with shape (N,).
        initial : Float64Array, optional
            Current estimate with shape (9,), the first starting homography.

        Returns
        -------
        Float64Array | None
            Parameters with shape (9,), or None when the weighted rows do not
            determine a homography.
        """
        is_used = np.greater(weights, 0.0)
        if int(np.count_nonzero(is_used)) < self.sample_size:
            return None
        candidates, is_determined = self._linear_solutions(
            rows[np.newaxis, is_used], weights[np.newaxis, is_used]
        )
        if not bool(is_determined.all()):
            return None
        return self.refinement.solve(self, rows, weights, initial, candidates)

    @override
    def to_model(self, parameters: Float64Array) -> RayHomography:
        """Wrap parameters (9,) in a :class:`RayHomography`."""
        return RayHomography.from_parameters(parameters)

    def linear_matrices(
        self, samples: Float64Array, weights: Float64Array
    ) -> Float64Array:
        """
        Solve the homographies of weighted rows by linear least squares.

        The rays of each view are whitened, every pair contributes the three rows
        of ``g2 x H' g1 = 0`` scaled by the square root of its weight, and the null
        vector follows from the singular value decomposition of the 9 x 9
        triangular factor of their QR decomposition; ``H = T2^-1 H' T1`` undoes
        the whitening.

        Parameters
        ----------
        samples : Float64Array
            Rows with shape (B, M, 6), M at least four.
        weights : Float64Array
            Non-negative weight of each row, with shape (B, M).

        Returns
        -------
        Float64Array
            Oriented homographies of unit norm with shape (B, 9).
        """
        return self._linear_solutions(samples, weights)[0]

    @staticmethod
    def _linear_solutions(
        samples: Float64Array, weights: Float64Array
    ) -> tuple[Float64Array, BoolArray]:
        # The homographies of :meth:`linear_matrices` and whether each is the only
        # one its rows allow: rays of all but one pair in a plane, or fewer than
        # four distinct ones, leave a second null vector.
        first = samples[..., :3]
        second = samples[..., 3:]
        first_transforms, _ = RayWhitener.whitening(first, weights)
        second_transforms, second_inverses = RayWhitener.whitening(second, weights)
        constraints = (
            HomographyAlgebra.constraint_rows(
                first @ first_transforms, second @ second_transforms
            )
            * np.sqrt(weights)[..., np.newaxis, np.newaxis]
        )
        triangular = np.linalg.qr(
            constraints.reshape(len(samples), -1, _PARAMETER_COUNT), mode="r"
        )
        _, values, right = np.linalg.svd(triangular)
        is_determined = np.greater(values[:, -2], _RANK_TOLERANCE * values[:, 0])
        conditioned = right[..., -1, :].reshape(-1, 3, 3)
        matrices = second_inverses @ conditioned @ first_transforms
        oriented = HomographyAlgebra.oriented(matrices, first, second, weights)
        return (oriented.reshape(-1, _PARAMETER_COUNT), is_determined)

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """Return the residual vectors of the distance with shape (K, N, C)."""
        return HomographyTransfer.from_rows(rows).residuals(
            parameters.reshape(-1, 3, 3), self.distance
        )

    def linearize(self, parameters: Float64Array, rows: Float64Array) -> Linearization:
        """
        Return the residual vectors (N, C) of one homography (9,) and their Jacobians.

        The Jacobians (N, C, 8) are taken in the coordinates of :meth:`retract`.
        """
        return HomographyTransfer.from_rows(rows).linearization(
            parameters.reshape(3, 3),
            HomographyAlgebra.tangents(parameters),
            self.distance,
        )

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """
        Move the unit homography along its tangents by ``steps`` (S, 8), back to unit norm.
        """
        tangents = HomographyAlgebra.tangents(parameters).reshape(8, _PARAMETER_COUNT)
        moved = parameters + steps @ tangents
        return moved / np.linalg.norm(moved, axis=-1, keepdims=True)
