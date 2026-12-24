from __future__ import annotations

import math

import numpy as np
from array_type import Float64Array, IntegerArray

from ..linear_algebra import LinearAlgebra
from ..ray_depths import RayDepths

_SWAP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_ESSENTIAL_VALUES: Float64Array = np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
) / math.sqrt(2.0)


class EssentialMatrices:
    """Essential matrices ``E = [t]x R`` of relative poses, for batches of rays."""

    @staticmethod
    def cross_matrices(vectors: Float64Array) -> Float64Array:
        """Return the matrices ``[v]x`` with ``[v]x @ w = v x w``, shape (..., 3, 3)."""
        zeros = np.zeros(vectors.shape[:-1])
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        return np.stack(
            [
                np.stack([zeros, -z, y], axis=-1),
                np.stack([z, zeros, -x], axis=-1),
                np.stack([-y, x, zeros], axis=-1),
            ],
            axis=-2,
        )

    @staticmethod
    def from_poses(rotations: Float64Array, translations: Float64Array) -> Float64Array:
        """Return ``[t]x R`` for rotations (..., 3, 3) and translations (..., 3)."""
        return EssentialMatrices.cross_matrices(translations) @ rotations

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
        Split essential matrices (..., 3, 3) into their four relative poses.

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
        centers = -np.squeeze(
            np.swapaxes(rotations, -1, -2) @ translations[..., np.newaxis], -1
        )
        directions = second @ rotations
        first_depths, second_depths = RayDepths.closest(
            np.zeros_like(first), first, centers[..., np.newaxis, :], directions
        )
        is_front = np.logical_and(
            np.greater(first_depths, 0.0), np.greater(second_depths, 0.0)
        )
        return is_front.astype(np.float64)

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
        rotations, translations = EssentialMatrices.decompositions(matrices)
        expanded_first = np.expand_dims(first, -3)
        expanded_second = np.expand_dims(second, -3)
        scores = (
            EssentialMatrices.in_front(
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
