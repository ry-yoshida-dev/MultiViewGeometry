from __future__ import annotations

import math

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..linear_algebra import LinearAlgebra
from ..ray_depths import RayDepths

_SWAP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_ESSENTIAL_VALUES: Float64Array = np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
) / math.sqrt(2.0)


class EssentialMatrixAlgebra:
    """Operations on essential matrices ``E = [t]x R`` of relative poses, for batches of rays."""

    @staticmethod
    def cross_matrices(vectors: Float64Array) -> Float64Array:
        """Return the matrices ``[v]x`` with ``[v]x @ w = v x w``, shape (..., 3, 3)."""
        return LinearAlgebra.cross_matrices(vectors)

    @staticmethod
    def from_poses(rotations: Float64Array, translations: Float64Array) -> Float64Array:
        """Return ``[t]x R`` for rotations (..., 3, 3) and translations (..., 3)."""
        return EssentialMatrixAlgebra.cross_matrices(translations) @ rotations

    @staticmethod
    def constraint_rows(first: Float64Array, second: Float64Array) -> Float64Array:
        """
        Return rows ``a`` with ``a @ E.ravel() = second @ E @ first``, shape (..., 9).
        """
        products = second[..., :, np.newaxis] * first[..., np.newaxis, :]
        return products.reshape(*LinearAlgebra.leading_shape(products, 2), 9)

    @staticmethod
    def nearest(matrices: Float64Array) -> Float64Array:
        """Project matrices (..., 3, 3) onto essential matrices of unit norm."""
        left, _, right = LinearAlgebra.svd(matrices)
        return left @ _ESSENTIAL_VALUES @ right

    @staticmethod
    def decompositions(matrices: Float64Array) -> tuple[Float64Array, Float64Array]:
        """
        Split matrices (..., 3, 3) into the four poses of their nearest essential matrices.

        The singular vectors of any matrix are those of its nearest essential
        matrix, so projecting and splitting share one singular value decomposition.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Rotations (..., 4, 3, 3) and unit translations (..., 4, 3).
        """
        left, _, right = LinearAlgebra.svd(matrices)
        left = left * np.sign(LinearAlgebra.determinants(left))[..., None, None]
        right = right * np.sign(LinearAlgebra.determinants(right))[..., None, None]
        first = left @ _SWAP @ right
        second = left @ _SWAP.T @ right
        direction = left[..., :, 2]
        rotations = np.stack([first, first, second, second], axis=-3)
        translations = np.stack([direction, -direction, direction, -direction], -2)
        return (rotations, translations)

    @staticmethod
    def exact_decompositions(
        matrices: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Split exact essential matrices (..., 3, 3) without a matrix decomposition.

        Scaled to ``|E|_F^2 = 2``, an essential matrix ``E = [t]x R`` has the
        cofactor matrix ``t t^T R``, whose columns are parallel to ``t``, and
        ``[t]x E = (t t^T - I) R``. Hence ``R = cof(E) - [t]x E`` for either sign of
        ``t``, the other rotation of the twisted pair being ``cof(E) + [t]x E``. The
        rotations are polished by one orthonormalization step.

        Parameters
        ----------
        matrices : Float64Array
            Essential matrices with equal non-zero singular values and a zero one.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            The two rotations (..., 2, 3, 3) and a unit translation (..., 3), of
            arbitrary sign.
        """
        norms = np.sqrt(0.5 * np.sum(matrices * matrices, axis=(-1, -2)))
        normalized = matrices / norms[..., np.newaxis, np.newaxis]
        columns = np.swapaxes(normalized, -1, -2)
        cofactor_columns = LinearAlgebra.cross(
            columns[..., [1, 2, 0], :], columns[..., [2, 0, 1], :]
        )
        lengths = LinearAlgebra.norms(cofactor_columns)
        longest = np.argmax(lengths, axis=-1)[..., np.newaxis, np.newaxis]
        translations = np.take_along_axis(cofactor_columns, longest, axis=-2)[..., 0, :]
        translations = translations / LinearAlgebra.norms(translations)[..., np.newaxis]
        cofactors = np.swapaxes(cofactor_columns, -1, -2)
        twisted = LinearAlgebra.cross_matrices(translations) @ normalized
        rotations = np.stack([cofactors - twisted, cofactors + twisted], axis=-3)
        return (LinearAlgebra.orthonormalized(rotations), translations)

    @staticmethod
    def front_poses(
        matrices: Float64Array, first: Float64Array, second: Float64Array
    ) -> tuple[Float64Array, Float64Array, BoolArray]:
        """
        Split exact essential matrices into the pose with the most rays in front.

        Each of the twisted pair of rotations is tried with both signs of the
        translation. Reversing the translation reverses both depths of every ray
        pair, so one triangulation per rotation counts the rays in front for both
        signs, and every ray of the sample votes: no single pair, which may lie near
        the baseline or at infinity, decides alone. A pair whose rays are parallel,
        toward a point at infinity or on the baseline, has no depths and does not
        vote.

        Parameters
        ----------
        matrices : Float64Array
            Exact essential matrices with shape (K, 3, 3).
        first, second : Float64Array
            The unit ray pairs of each matrix, with shape (K, N, 3).

        Returns
        -------
        tuple[Float64Array, Float64Array, BoolArray]
            Rotations (K, 3, 3), unit translations (K, 3), and whether the pose puts
            every ray pair that has depths in front of both cameras, and at least
            one, (K,).
        """
        rotations, translations = EssentialMatrixAlgebra.exact_decompositions(matrices)
        # Depths for the translation +t; those for -t are their negatives.
        centers = -np.squeeze(
            np.swapaxes(rotations, -1, -2) @ translations[:, np.newaxis, :, np.newaxis],
            -1,
        )
        first_depths, second_depths = RayDepths.closest(
            np.zeros_like(first[:, np.newaxis]),
            first[:, np.newaxis],
            centers[:, :, np.newaxis, :],
            second[:, np.newaxis] @ rotations,
        )
        positive = np.logical_and(
            np.greater(first_depths, 0.0), np.greater(second_depths, 0.0)
        )
        negative = np.logical_and(
            np.less(first_depths, 0.0), np.less(second_depths, 0.0)
        )
        # Counts (K, 4) for (R1, +t), (R2, +t), (R1, -t), (R2, -t).
        counts = np.concatenate(
            [np.sum(positive, axis=-1), np.sum(negative, axis=-1)], axis=-1
        )
        voter_counts = np.sum(np.isfinite(first_depths), axis=-1)
        choices = np.argmax(counts, axis=-1)
        indices = np.arange(len(matrices))
        signs = np.where(choices < 2, 1.0, -1.0)
        return (
            rotations[indices, choices % 2],
            signs[:, np.newaxis] * translations,
            np.greater(counts[indices, choices], 0)
            & np.equal(counts[indices, choices], voter_counts[indices, choices % 2]),
        )

    @staticmethod
    def in_front(
        rotations: Float64Array,
        translations: Float64Array,
        first: Float64Array,
        second: Float64Array,
    ) -> Float64Array:
        """
        Tell which correspondences triangulate in front of both cameras.

        Parameters
        ----------
        rotations, translations : Float64Array
            Relative poses with shapes (..., 3, 3) and (..., 3).
        first, second : Float64Array
            Unit rays with shape (..., N, 3), broadcast against the poses.

        Returns
        -------
        Float64Array
            1.0 where both depths are positive and 0.0 elsewhere, shape (..., N).
        """
        first_depths, second_depths = EssentialMatrixAlgebra._depths(
            rotations, translations, first, second
        )
        is_front = np.logical_and(
            np.greater(first_depths, 0.0), np.greater(second_depths, 0.0)
        )
        return is_front.astype(np.float64)

    @staticmethod
    def behind(
        rotations: Float64Array,
        translations: Float64Array,
        first: Float64Array,
        second: Float64Array,
    ) -> BoolArray:
        """
        Tell which correspondences triangulate behind a camera.

        Not the opposite of :meth:`in_front`: a pair whose rays are parallel, toward
        a point at infinity or on the baseline, has no depths and is neither.

        Parameters
        ----------
        rotations, translations : Float64Array
            Relative poses with shapes (..., 3, 3) and (..., 3).
        first, second : Float64Array
            Unit rays with shape (..., N, 3), broadcast against the poses.

        Returns
        -------
        BoolArray
            Whether a depth is zero or negative, shape (..., N).
        """
        first_depths, second_depths = EssentialMatrixAlgebra._depths(
            rotations, translations, first, second
        )
        return np.logical_or(
            np.less_equal(first_depths, 0.0), np.less_equal(second_depths, 0.0)
        )

    @staticmethod
    def _depths(
        rotations: Float64Array,
        translations: Float64Array,
        first: Float64Array,
        second: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        # Depths of the correspondences from both cameras, NaN for parallel rays.
        centers = -np.squeeze(
            np.swapaxes(rotations, -1, -2) @ translations[..., np.newaxis], -1
        )
        return RayDepths.closest(
            np.zeros_like(first),
            first,
            centers[..., np.newaxis, :],
            second @ rotations,
        )

    @staticmethod
    def best_decompositions(
        matrices: Float64Array,
        first: Float64Array,
        second: Float64Array,
        weights: Float64Array,
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        """
        Pick the decomposition of each essential matrix with the most weight in front.

        Parameters
        ----------
        matrices : Float64Array
            Essential matrices with shape (K, 3, 3).
        first, second : Float64Array
            Unit rays with shape (K, N, 3) or (N, 3).
        weights : Float64Array
            Weight of each correspondence, broadcast to (K, N).

        Returns
        -------
        tuple[Float64Array, Float64Array, Float64Array]
            Rotations (K, 3, 3), translations (K, 3), and the fraction of the
            weight in front, (K,).
        """
        rotations, translations = EssentialMatrixAlgebra.decompositions(matrices)
        expanded_first = np.expand_dims(first, -3)
        expanded_second = np.expand_dims(second, -3)
        scores = (
            EssentialMatrixAlgebra.in_front(
                rotations, translations, expanded_first, expanded_second
            )
            * np.expand_dims(weights, -2)
        ).sum(axis=-1)
        totals = np.sum(
            np.broadcast_to(weights, (len(matrices), first.shape[-2])), axis=-1
        )
        choices: IntegerArray = np.argmax(scores, axis=-1)
        indices = np.arange(len(matrices))
        fractions = scores[indices, choices] / np.where(totals > 0.0, totals, 1.0)
        return (rotations[indices, choices], translations[indices, choices], fractions)
