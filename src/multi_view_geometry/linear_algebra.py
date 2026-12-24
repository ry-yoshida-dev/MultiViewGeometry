from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array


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
    def condition_numbers(matrices: Float64Array) -> Float64Array:
        """Return the 2-norm condition numbers of matrices (..., N, N), shape (...,)."""
        return cast(Float64Array, np.linalg.cond(matrices))

    @staticmethod
    def cross(first: Float64Array, second: Float64Array) -> Float64Array:
        """Return the cross products of vectors broadcast over (..., 3)."""
        return np.cross(first, second)

    @staticmethod
    def leading_shape(array: Float64Array, trailing: int) -> tuple[int, ...]:
        """Return the shape of ``array`` without its last ``trailing`` axes."""
        return cast(tuple[int, ...], array.shape[: array.ndim - trailing])
