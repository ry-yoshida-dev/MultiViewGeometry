from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra


class HomographyAlgebra:
    """
    Operations on homographies ``f2 ~ H f1`` between the rays of two views, for batches of rays.

    Rays are directions, not lines through the origin: a homography maps a ray in
    front of the first camera onto a positive multiple of the ray in front of the
    second, so its sign matters. Every matrix returned here is oriented that way
    and scaled to unit Frobenius norm.
    """

    @staticmethod
    def constraint_rows(first: Float64Array, second: Float64Array) -> Float64Array:
        """
        Return the rows ``A`` with ``A @ H.ravel() = f2 x (H f1)``, shape (..., 3, 9).

        All three components of the cross product are kept. Two of them suffice
        for a single ray pair, but which two depends on the ray, and keeping all
        three treats rays in every direction alike, including those beyond 90
        degrees from the optical axis.

        Parameters
        ----------
        first, second : Float64Array
            Rays with shape (..., 3).
        """
        crosses = LinearAlgebra.cross_matrices(second)
        rows = crosses[..., :, :, np.newaxis] * first[..., np.newaxis, np.newaxis, :]
        return rows.reshape(*LinearAlgebra.leading_shape(rows, 3), 3, 9)

    @staticmethod
    def four_point(
        first: Float64Array, second: Float64Array
    ) -> tuple[Float64Array, BoolArray]:
        """
        Solve the homographies of four ray pairs in closed form.

        With ``A = [f_0 f_1 f_2]`` and ``A c = f_3`` in each view, the homography
        ``H = A_2 diag(c_2 / c_1) A_1^-1`` maps the first frame of four rays onto the
        second (the projective basis method), and ``H f1_k = (c2_k / c1_k) f2_k``.
        Only cross and triple products are needed, no decomposition. Each is
        formed from differences of the rays, ``f_1 x (f_2 - f_1)`` for ``f_1 x f_2``,
        so that rays of a narrow field of view keep full relative precision.

        Parameters
        ----------
        first, second : Float64Array
            Unit rays of B samples with shape (B, 4, 3).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Oriented matrices of unit norm with shape (B, 3, 3), not finite for
            degenerate samples, and whether each maps all four first rays onto
            positive multiples of the second rays, (B,).
        """
        adjugate, determinants, replaced = HomographyAlgebra._frame(first)
        _, second_determinants, second_replaced = HomographyAlgebra._frame(second)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scales = (second_replaced * determinants[:, np.newaxis]) / (
                replaced * second_determinants[:, np.newaxis]
            )
            matrices = (
                np.swapaxes(second[:, :3] * scales[..., np.newaxis], -1, -2) @ adjugate
            ) / determinants[:, np.newaxis, np.newaxis]
            norms = np.sqrt(np.sum(matrices * matrices, axis=(-1, -2)))
            matrices /= norms[:, np.newaxis, np.newaxis]
        is_consistent = np.all(np.greater(scales, 0.0), axis=-1)
        is_consistent &= np.isfinite(norms) & np.greater(norms, 0.0)
        return (matrices, is_consistent)

    @staticmethod
    def spreads(rays: Float64Array) -> Float64Array:
        """
        Return how far each sample of four rays is from having three in one plane.

        For every three of the four rays, the absolute triple product is divided
        by the summed squared cross products of their pairs, which makes it
        independent of the field of view: about the sine of the smallest angle of
        the triangle the three image points form. Three collinear image points, or
        two coincident ones, give zero.

        Parameters
        ----------
        rays : Float64Array
            Unit rays of B samples with shape (B, 4, 3).

        Returns
        -------
        Float64Array
            The smallest ratio over the four triples, (B,).
        """
        adjugate, determinants, replaced = HomographyAlgebra._frame(rays)
        last = rays[:, 3]
        # Squared cross products of the pairs (1, 2), (2, 0), (0, 1), then of each
        # ray with the last one.
        pairs = np.sum(adjugate * adjugate, axis=-1)
        with_last = np.sum(
            LinearAlgebra.cross(rays[:, :3], last[:, np.newaxis] - rays[:, :3]) ** 2,
            axis=-1,
        )
        triples = np.abs(np.concatenate([determinants[:, np.newaxis], replaced], -1))
        scales = np.stack(
            [
                pairs[:, 0] + pairs[:, 1] + pairs[:, 2],
                pairs[:, 0] + with_last[:, 1] + with_last[:, 2],
                pairs[:, 1] + with_last[:, 2] + with_last[:, 0],
                pairs[:, 2] + with_last[:, 0] + with_last[:, 1],
            ],
            axis=-1,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(np.greater(scales, 0.0), triples / scales, 0.0)
        return np.min(ratios, axis=-1)

    @staticmethod
    def oriented(
        matrices: Float64Array,
        first: Float64Array,
        second: Float64Array,
        weights: Float64Array,
    ) -> Float64Array:
        """
        Scale matrices to unit norm, with the sign that maps the most weight forward.

        Parameters
        ----------
        matrices : Float64Array
            Matrices with shape (K, 3, 3), of any scale and sign.
        first, second : Float64Array
            Unit rays with shape (K, N, 3).
        weights : Float64Array
            Non-negative weight of each ray pair, with shape (K, N).

        Returns
        -------
        Float64Array
            Matrices with shape (K, 3, 3) and unit Frobenius norm, for which the
            weighted vote of the signs of ``f2 . (H f1)`` is not negative.
        """
        mapped = first @ np.swapaxes(matrices, -1, -2)
        votes = np.sum(weights * np.sign(LinearAlgebra.dot(mapped, second)), axis=-1)
        signs = np.where(np.less(votes, 0.0), -1.0, 1.0)
        norms = np.sqrt(np.sum(matrices * matrices, axis=(-1, -2)))
        return matrices * (signs / norms)[:, np.newaxis, np.newaxis]

    @staticmethod
    def tangents(parameters: Float64Array) -> Float64Array:
        """
        Return an orthonormal basis (8, 3, 3) of the matrices orthogonal to a unit one.

        The basis is the Householder reflection that maps the unit matrix onto a
        coordinate axis, without that axis; it depends only on the matrix, so the
        local coordinates of a homography are the same wherever they are built.

        Parameters
        ----------
        parameters : Float64Array
            One homography ``H.ravel()`` with shape (9,) and unit norm.
        """
        axis = int(np.argmax(np.abs(parameters)))
        reflector = parameters.copy()
        reflector[axis] += 1.0 if parameters[axis] >= 0.0 else -1.0
        reflection = np.eye(9) - (2.0 / float(reflector @ reflector)) * np.outer(
            reflector, reflector
        )
        return np.delete(reflection, axis, axis=0).reshape(8, 3, 3)

    @staticmethod
    def _frame(
        rays: Float64Array,
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        # For A = [f_0 f_1 f_2] of each sample (B, 4, 3): the rows of the adjugate,
        # f_1 x f_2, f_2 x f_0 and f_0 x f_1, with shape (B, 3, 3); det A, (B,); and
        # the triple products with f_3 in place of each column, (B, 3), so that
        # A^-1 f_3 = replaced / det A. Each product starts from a difference of rays,
        # since a cross product is orthogonal to both of its factors.
        first, second, third, last = (rays[:, index] for index in range(4))
        adjugate = np.stack(
            [
                LinearAlgebra.cross(second, third - second),
                LinearAlgebra.cross(third, first - third),
                LinearAlgebra.cross(first, second - first),
            ],
            axis=1,
        )
        determinants = LinearAlgebra.dot(adjugate[:, 0], first - second)
        replaced = np.stack(
            [
                LinearAlgebra.dot(adjugate[:, 0], last - second),
                LinearAlgebra.dot(adjugate[:, 1], last - third),
                LinearAlgebra.dot(adjugate[:, 2], last - first),
            ],
            axis=-1,
        )
        return (adjugate, determinants, replaced)
