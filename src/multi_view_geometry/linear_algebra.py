from __future__ import annotations

from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array


class LinearAlgebra:
    """Batched NumPy linear algebra with float64 result types."""

    @staticmethod
    def svd(
        matrices: Float64Array, is_full: bool = False
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        """Return ``U``, the singular values, and ``V^T`` of matrices (..., M, N)."""
        left, values, right = np.linalg.svd(matrices, full_matrices=is_full)
        return (left, values, right)

    @staticmethod
    def determinants(matrices: Float64Array) -> Float64Array:
        """Return the determinants of matrices (..., N, N), shape (...,)."""
        return cast(Float64Array, np.linalg.det(matrices))

    @staticmethod
    def cross(first: Float64Array, second: Float64Array) -> Float64Array:
        """
        Return the cross products of vectors broadcast over (..., 3).

        Written out by components, which is several times faster than ``np.cross``
        on small batches.
        """
        x1, y1, z1 = first[..., 0], first[..., 1], first[..., 2]
        x2, y2, z2 = second[..., 0], second[..., 1], second[..., 2]
        products = np.empty(np.broadcast_shapes(first.shape, second.shape))
        products[..., 0] = y1 * z2 - z1 * y2
        products[..., 1] = z1 * x2 - x1 * z2
        products[..., 2] = x1 * y2 - y1 * x2
        return products

    @staticmethod
    def dot(first: Float64Array, second: Float64Array) -> Float64Array:
        """Return the dot products of vectors broadcast over (..., 3), shape (...,)."""
        return (
            first[..., 0] * second[..., 0]
            + first[..., 1] * second[..., 1]
            + first[..., 2] * second[..., 2]
        )

    @staticmethod
    def norms(vectors: Float64Array) -> Float64Array:
        """Return the Euclidean norms of vectors (..., 3), shape (...,)."""
        return cast(Float64Array, np.sqrt(LinearAlgebra.dot(vectors, vectors)))

    @staticmethod
    def cross_matrices(vectors: Float64Array) -> Float64Array:
        """Return the matrices ``[v]x`` with ``[v]x @ w = v x w``, shape (..., 3, 3)."""
        matrices = np.zeros((*vectors.shape, 3))
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        matrices[..., 0, 1] = -z
        matrices[..., 0, 2] = y
        matrices[..., 1, 0] = z
        matrices[..., 1, 2] = -x
        matrices[..., 2, 0] = -y
        matrices[..., 2, 1] = x
        return matrices

    @staticmethod
    def tangent_projectors(units: Float64Array, scales: Float64Array) -> Float64Array:
        """
        Return ``(I - u u^T) / s`` for unit vectors (..., 3) and scales (...,).

        This is the derivative of ``x / |x|`` at ``x = s u``.
        """
        outer = units[..., :, np.newaxis] * units[..., np.newaxis, :]
        return (np.eye(3) - outer) / scales[..., np.newaxis, np.newaxis]

    @staticmethod
    def tangent_bases(units: Float64Array) -> Float64Array:
        """
        Return orthonormal bases (..., 3, 2) of the planes normal to unit vectors (..., 3).

        The first column is normal to the vector and to the coordinate axis it is
        least aligned with, and the second completes the right-handed frame
        ``(b1, b2, u)``: ``b1 x b2 = u``, ``u x b1 = b2`` and ``u x b2 = -b1``.
        """
        axes = np.argmin(np.abs(units), axis=-1)
        first = LinearAlgebra.cross(units, np.eye(3)[axes])
        first /= LinearAlgebra.norms(first)[..., np.newaxis]
        second = LinearAlgebra.cross(units, first)
        return np.stack([first, second], axis=-1)

    @staticmethod
    def regular_solve(
        matrices: Float64Array,
        right_hand_sides: Float64Array,
        maximum_condition: float | None = None,
    ) -> tuple[Float64Array, BoolArray]:
        """
        Solve square systems, skipping the singular ones instead of raising.

        Parameters
        ----------
        matrices : Float64Array
            Matrices with shape (..., N, N).
        right_hand_sides : Float64Array
            Right-hand sides with shape (..., N, R).
        maximum_condition : float | None
            Largest accepted 2-norm condition number of each matrix after its rows
            are scaled to unit length, or None to skip only exactly singular
            matrices. A bound below ``1 / (N * eps)`` also skips the numerically
            singular ones, whose factorization may otherwise meet an exactly zero
            pivot even though their determinant rounds to a nonzero value.

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Solutions with shape (..., N, R), meaningless where the matrix is
            skipped, and whether each matrix is regular, (...,).

        Raises
        ------
        ValueError
            If ``maximum_condition`` is below 1.
        """
        if maximum_condition is not None and not maximum_condition >= 1.0:
            raise ValueError("maximum_condition must be at least 1.")
        determinants = np.linalg.slogdet(matrices)
        signs = cast(Float64Array, determinants.sign)
        logarithms = cast(Float64Array, determinants.logabsdet)
        is_regular = np.not_equal(signs, 0.0) & np.isfinite(logarithms)
        size = cast(int, matrices.shape[-1])
        identity = np.broadcast_to(np.eye(size), matrices.shape)
        safe = np.where(is_regular[..., np.newaxis, np.newaxis], matrices, identity)
        if maximum_condition is not None:
            rows = safe / np.linalg.norm(safe, axis=-1, keepdims=True)
            values = np.linalg.svd(rows, compute_uv=False)
            is_regular &= np.greater_equal(
                values[..., -1] * maximum_condition, values[..., 0]
            )
            safe = np.where(is_regular[..., np.newaxis, np.newaxis], safe, identity)
        solutions = np.linalg.solve(safe, right_hand_sides)
        return (solutions, is_regular)

    @staticmethod
    def symmetric_solve(
        matrices: Float64Array, vectors: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        """
        Solve symmetric 3 x 3 systems in closed form by their adjugates.

        Parameters
        ----------
        matrices : Float64Array
            Symmetric matrices with shape (..., 3, 3).
        vectors : Float64Array
            Right-hand sides with shape (..., 3).

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Solutions with shape (..., 3), not finite where a determinant is zero,
            and the determinants, (...,).
        """
        a, b, c = matrices[..., 0, 0], matrices[..., 0, 1], matrices[..., 0, 2]
        d, e, f = matrices[..., 1, 1], matrices[..., 1, 2], matrices[..., 2, 2]
        adjugate_00 = d * f - e * e
        adjugate_01 = c * e - b * f
        adjugate_02 = b * e - c * d
        adjugate_11 = a * f - c * c
        adjugate_12 = b * c - a * e
        adjugate_22 = a * d - b * b
        determinants = a * adjugate_00 + b * adjugate_01 + c * adjugate_02
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        solutions = np.empty(np.broadcast_shapes(vectors.shape, matrices.shape[:-1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1.0 / determinants
            solutions[..., 0] = (
                adjugate_00 * x + adjugate_01 * y + adjugate_02 * z
            ) * inverse
            solutions[..., 1] = (
                adjugate_01 * x + adjugate_11 * y + adjugate_12 * z
            ) * inverse
            solutions[..., 2] = (
                adjugate_02 * x + adjugate_12 * y + adjugate_22 * z
            ) * inverse
        return (solutions, determinants)

    @staticmethod
    def symmetric_inverses(matrices: Float64Array) -> tuple[Float64Array, Float64Array]:
        """
        Invert symmetric 3 x 3 matrices in closed form by their adjugates.

        Parameters
        ----------
        matrices : Float64Array
            Symmetric matrices with shape (..., 3, 3).

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Inverses with shape (..., 3, 3), not finite where a determinant is
            zero, and the determinants, (...,).
        """
        a, b, c = matrices[..., 0, 0], matrices[..., 0, 1], matrices[..., 0, 2]
        d, e, f = matrices[..., 1, 1], matrices[..., 1, 2], matrices[..., 2, 2]
        adjugate_00 = d * f - e * e
        adjugate_01 = c * e - b * f
        adjugate_02 = b * e - c * d
        adjugate_11 = a * f - c * c
        adjugate_12 = b * c - a * e
        adjugate_22 = a * d - b * b
        determinants = a * adjugate_00 + b * adjugate_01 + c * adjugate_02
        inverses = np.empty(matrices.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1.0 / determinants
        for row, column, adjugate in (
            (0, 0, adjugate_00),
            (0, 1, adjugate_01),
            (0, 2, adjugate_02),
            (1, 1, adjugate_11),
            (1, 2, adjugate_12),
            (2, 2, adjugate_22),
        ):
            with np.errstate(invalid="ignore"):
                inverses[..., row, column] = adjugate * inverse
            inverses[..., column, row] = inverses[..., row, column]
        return (inverses, determinants)

    @staticmethod
    def orthonormalized(matrices: Float64Array) -> Float64Array:
        """
        Return nearly orthogonal matrices (..., 3, 3) moved closer to orthogonal.

        One step of the Bjorck-Bowie iteration ``R (3 I - R^T R) / 2`` squares the
        deviation from orthogonality without a decomposition.
        """
        gram = np.swapaxes(matrices, -1, -2) @ matrices
        return 1.5 * matrices - 0.5 * (matrices @ gram)

    @staticmethod
    def einsum(subscripts: str, *operands: Float64Array) -> Float64Array:
        """Return ``numpy.einsum`` of real operands, typed as a float array."""
        return cast(Float64Array, np.einsum(subscripts, *operands))

    @staticmethod
    def components(array: Float64Array) -> tuple[Float64Array, ...]:
        """Return the slices of ``array`` along its last axis, as views."""
        count = cast(int, array.shape[-1])
        return tuple(array[..., index] for index in range(count))

    @staticmethod
    def leading_shape(array: Float64Array, trailing: int) -> tuple[int, ...]:
        """Return the shape of ``array`` without its last ``trailing`` axes."""
        return cast(tuple[int, ...], array.shape[: array.ndim - trailing])
