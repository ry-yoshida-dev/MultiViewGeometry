from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..essential_matrices import EssentialMatrices
from ..solver import RelativePoseSolver


def _monomials() -> list[tuple[int, int, int]]:
    # Cubic monomials first, then the ten that span the quotient ring:
    # x^2, xy, xz, y^2, yz, z^2, x, y, z, 1.
    cubic = [(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1)]
    cubic += [(1, 0, 2), (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)]
    quadratic = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
    return cubic + quadratic + [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]


_MONOMIALS = _monomials()
_INDEX = {exponents: index for index, exponents in enumerate(_MONOMIALS)}


def _product_table() -> Float64Array:
    table = np.zeros((20, 20, 20))
    for (i, left), (j, right) in product(enumerate(_MONOMIALS), repeat=2):
        exponents = (left[0] + right[0], left[1] + right[1], left[2] + right[2])
        if exponents in _INDEX:
            table[i, j, _INDEX[exponents]] = 1.0
    return table.reshape(400, 20)


_PRODUCTS = _product_table()
# Multiplying the quotient basis by x: the first six products are cubic and are
# reduced by the elimination; the last four stay in the basis.
_CUBIC_PRODUCTS = [0, 1, 2, 3, 4, 5]
_BASIS_PRODUCTS = [(6, 0), (7, 1), (8, 2), (9, 6)]
_LINEAR_MONOMIALS = [_INDEX[(1, 0, 0)], _INDEX[(0, 1, 0)], _INDEX[(0, 0, 1)], 19]
_CONDITION_LIMIT = 1e12
_BASIS_MIXING, _ = np.linalg.qr(
    np.array(
        [
            [0.62, -0.31, 0.47, 0.18],
            [0.25, 0.71, -0.12, 0.53],
            [-0.44, 0.17, 0.66, 0.29],
            [0.36, 0.41, 0.22, -0.69],
        ]
    )
)
_IMAGINARY_TOLERANCE = 1e-8


@dataclass(frozen=True)
class FivePointRelativePoseSolver(RelativePoseSolver):
    """
    Minimal relative pose from five ray pairs (Stewenius, Engels and Nistér, 2006).

    The essential matrix lies in the four-dimensional null space of the five
    epipolar constraints. Its cubic constraints are solved through the eigenvectors
    of a 10 x 10 action matrix, giving up to ten essential matrices per sample. It
    works for planar scenes, where the eight-point method degenerates.
    """

    @property
    @override
    def sample_size(self) -> int:
        """Return 5."""
        return 5

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Solve each sample of five rows (B, 5, 6) for its poses (K, 12).
        """
        constraints = EssentialMatrices.constraint_rows(
            samples[..., :3], samples[..., 3:]
        )
        _, _, right = LinearAlgebra.svd(constraints, is_full=True)
        # The decomposition may return a null-space basis aligned with the scene,
        # such as one orthogonal to the pure-translation solution, which would put
        # that solution at infinity; a fixed generic rotation of the basis avoids it.
        bases = (_BASIS_MIXING @ right[:, 5:]).reshape(-1, 4, 3, 3)
        coefficients = self._constraint_coefficients(bases)
        cubic = coefficients[..., :10]
        is_solvable = np.less(LinearAlgebra.condition_numbers(cubic), _CONDITION_LIMIT)
        identity = np.broadcast_to(np.eye(10), cubic.shape)
        safe = np.where(is_solvable[:, np.newaxis, np.newaxis], cubic, identity)
        reductions = np.linalg.solve(safe, coefficients[..., 10:])
        action = np.zeros_like(reductions)
        action[:, :6] = -reductions[:, _CUBIC_PRODUCTS]
        for row, column in _BASIS_PRODUCTS:
            action[:, row, column] = 1.0
        eigenvalues, eigenvectors = np.linalg.eig(action)
        is_real = np.less_equal(
            np.abs(eigenvalues.imag),
            _IMAGINARY_TOLERANCE * np.maximum(1.0, np.abs(eigenvalues.real)),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            unknowns = eigenvectors[:, 6:9, :] / eigenvectors[:, 9:10, :]
        weights = np.concatenate(
            [unknowns.real, np.ones((len(samples), 1, 10))], axis=1
        )
        matrices = np.swapaxes(weights, 1, 2) @ bases.reshape(-1, 4, 9)
        is_kept = is_real & is_solvable[:, np.newaxis]
        is_kept &= np.all(np.isfinite(matrices), axis=-1)
        sample_indices = np.nonzero(is_kept)[0]
        return self.poses_in_front(
            matrices[is_kept].reshape(-1, 3, 3), samples, sample_indices
        )

    @staticmethod
    def _multiply(left: Float64Array, right: Float64Array) -> Float64Array:
        outer = left[..., :, np.newaxis] * right[..., np.newaxis, :]
        return outer.reshape(*LinearAlgebra.leading_shape(outer, 2), 400) @ _PRODUCTS

    @staticmethod
    def _constraint_coefficients(bases: Float64Array) -> Float64Array:
        # E = x E1 + y E2 + z E3 + E4, entries as polynomials over the monomials.
        entries = np.zeros((len(bases), 3, 3, 20))
        entries[..., _LINEAR_MONOMIALS] = np.moveaxis(bases, 1, -1)
        multiply = FivePointRelativePoseSolver._multiply
        gram = multiply(
            entries[:, :, np.newaxis, :, :], entries[:, np.newaxis, :, :, :]
        ).sum(axis=3)
        trace = gram[:, 0, 0] + gram[:, 1, 1] + gram[:, 2, 2]
        cubic = multiply(
            gram[:, :, :, np.newaxis, :], entries[:, np.newaxis, :, :, :]
        ).sum(axis=2)
        trace_terms = multiply(trace[:, np.newaxis, np.newaxis, :], entries)
        cubic_constraints = (2.0 * cubic - trace_terms).reshape(-1, 9, 20)
        minors = multiply(entries[:, 1, [1, 2, 0]], entries[:, 2, [2, 0, 1]])
        minors -= multiply(entries[:, 1, [2, 0, 1]], entries[:, 2, [1, 2, 0]])
        determinant = multiply(entries[:, 0], minors).sum(axis=1)
        return np.concatenate([determinant[:, np.newaxis], cubic_constraints], axis=1)
