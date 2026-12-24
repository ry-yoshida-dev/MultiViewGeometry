from __future__ import annotations

from itertools import product

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra

# Monomials in (x, y, z) up to degree three: the ten cubic ones first, then the ten
# that span the quotient ring, x^2, xy, xz, y^2, yz, z^2, x, y, z, 1. Homogenized by
# a fourth unknown w, all twenty are the cubic monomials in (x, y, z, w).
_CUBIC = [
    (3, 0, 0),
    (2, 1, 0),
    (2, 0, 1),
    (1, 2, 0),
    (1, 1, 1),
    (1, 0, 2),
    (0, 3, 0),
    (0, 2, 1),
    (0, 1, 2),
    (0, 0, 3),
]
_QUADRATIC = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
_LINEAR = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]
_MONOMIALS = _CUBIC + _QUADRATIC + _LINEAR
_INDEX = {exponents: index for index, exponents in enumerate(_MONOMIALS)}
# The cubic block is eliminated only while it stays numerically regular; beyond
# this bound the action matrix carries no information about the solutions.
_MAXIMUM_ELIMINATION_CONDITION = 1.0 / (10 * float(np.finfo(np.float64).eps))
_LOW = _QUADRATIC + _LINEAR
_LOW_INDEX = {exponents: index for index, exponents in enumerate(_LOW)}


def _sum(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, int, int]:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _linear_products() -> Float64Array:
    # Products of two linear forms in (x, y, z, 1), as polynomials of degree two.
    table = np.zeros((16, 10))
    for (i, left), (j, right) in product(enumerate(_LINEAR), repeat=2):
        table[4 * i + j, _LOW_INDEX[_sum(left, right)]] = 1.0
    return table


def _cubic_products() -> Float64Array:
    # Products of a polynomial of degree two and a linear form, of degree three.
    table = np.zeros((40, 20))
    for (i, left), (j, right) in product(enumerate(_LOW), enumerate(_LINEAR)):
        table[4 * i + j, _INDEX[_sum(left, right)]] = 1.0
    return table


def _homogeneous_derivatives() -> tuple[Float64Array, list[int], list[int]]:
    # d(monomial j)/d(unknown k) as a combination of the ten quadratic monomials in
    # (x, y, z, w), and the index pairs that form those quadratic monomials.
    exponents = [(*m, 3 - sum(m)) for m in _MONOMIALS]
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    quadratic: list[tuple[int, ...]] = []
    for i, j in pairs:
        powers = [0, 0, 0, 0]
        powers[i] += 1
        powers[j] += 1
        quadratic.append(tuple(powers))
    index = {powers: position for position, powers in enumerate(quadratic)}
    table = np.zeros((20, 4, 10))
    for j, monomial in enumerate(exponents):
        for k in range(4):
            if monomial[k] > 0:
                lowered = list(monomial)
                lowered[k] -= 1
                table[j, k, index[tuple(lowered)]] = monomial[k]
    return table, [i for i, _ in pairs], [j for _, j in pairs]


_LINEAR_PRODUCTS = _linear_products()
_CUBIC_PRODUCTS = _cubic_products()
_DERIVATIVES, _QUADRATIC_LEFT, _QUADRATIC_RIGHT = _homogeneous_derivatives()
# Multiplying the quotient basis by x: the first six products are cubic and are
# reduced by the elimination; the last four stay in the basis.
_REDUCED_ROWS = [0, 1, 2, 3, 4, 5]
_SHIFTED = [(6, 0), (7, 1), (8, 2), (9, 6)]


class FivePointPolynomials:
    """
    The ten cubic constraints of the five-point problem and their numerical solution.

    The essential matrix is ``E = x E1 + y E2 + z E3 + w E4`` for a basis of the
    null space of the five epipolar constraints. Its determinant and the nine
    entries of ``2 E E^T E - tr(E E^T) E`` vanish, ten cubic equations in
    ``(x, y, z, w)`` (Stewenius, Engels and Nistér, 2006).
    """

    @staticmethod
    def coefficients(bases: Float64Array) -> Float64Array:
        """
        Return the coefficients (B, 10, 20) of the constraints for bases (B, 4, 3, 3).

        Each product of two polynomial matrices is one ``einsum`` over the basis
        indices followed by a product with a small table that collects equal
        monomials, so no product is formed over all twenty monomials.
        """
        count = len(bases)
        entries = np.moveaxis(bases, 1, -1)
        gram = (
            LinearAlgebra.einsum("bika,bjkc->bijac", entries, entries).reshape(
                count, 3, 3, 16
            )
            @ _LINEAR_PRODUCTS
        )
        trace = gram[:, 0, 0] + gram[:, 1, 1] + gram[:, 2, 2]
        cubic = (
            LinearAlgebra.einsum("bika,bkjc->bijac", gram, entries).reshape(
                count, 3, 3, 40
            )
            @ _CUBIC_PRODUCTS
        )
        trace_terms = (
            LinearAlgebra.einsum("ba,bijc->bijac", trace, entries).reshape(
                count, 3, 3, 40
            )
            @ _CUBIC_PRODUCTS
        )
        constraints = (2.0 * cubic - trace_terms).reshape(count, 9, 20)
        second, third = entries[:, 1], entries[:, 2]
        minors = LinearAlgebra.einsum(
            "bja,bjc->bjac", second[:, [1, 2, 0]], third[:, [2, 0, 1]]
        ) - LinearAlgebra.einsum(
            "bja,bjc->bjac", second[:, [2, 0, 1]], third[:, [1, 2, 0]]
        )
        minors = minors.reshape(count, 3, 16) @ _LINEAR_PRODUCTS
        determinant = (
            LinearAlgebra.einsum("bja,bjc->bac", minors, entries[:, 0]).reshape(
                count, 40
            )
            @ _CUBIC_PRODUCTS
        )
        return np.concatenate([determinant[:, np.newaxis], constraints], axis=1)

    @staticmethod
    def action_matrices(coefficients: Float64Array) -> tuple[Float64Array, BoolArray]:
        """
        Return the matrices (B, 10, 10) of multiplication by x in the quotient ring.

        The eigenvalues of each are the values of ``x / w`` at the solutions, and
        the entries 6 to 9 of the eigenvectors are proportional to ``(x, y, z, w)``.

        Returns
        -------
        tuple[Float64Array, BoolArray]
            The matrices, and whether the cubic block is numerically regular so
            that it could be eliminated, (B,).
        """
        reductions, is_solvable = LinearAlgebra.regular_solve(
            coefficients[..., :10],
            coefficients[..., 10:],
            maximum_condition=_MAXIMUM_ELIMINATION_CONDITION,
        )
        actions = np.zeros_like(reductions)
        actions[:, :6] = -reductions[:, _REDUCED_ROWS]
        for row, column in _SHIFTED:
            actions[:, row, column] = 1.0
        return (actions, is_solvable)

    @staticmethod
    def derivative_tables(coefficients: Float64Array) -> Float64Array:
        """
        Return tables (B, 10, 4, 10) giving the Jacobians of the constraints.

        Contracting a table with the ten quadratic monomials of ``(x, y, z, w)``
        gives the derivatives (10, 4) of the constraints at that point.
        """
        tables = coefficients @ _DERIVATIVES.reshape(20, 40)
        return tables.reshape(*LinearAlgebra.leading_shape(coefficients, 1), 4, 10)

    @staticmethod
    def polished(
        tables: Float64Array, points: Float64Array, iterations: int
    ) -> tuple[Float64Array, Float64Array]:
        """
        Refine unit solutions ``(x, y, z, w)`` by Gauss-Newton on the unit sphere.

        The ten constraints are homogeneous, so a solution is a direction; each step
        solves the linearized constraints by least squares within the tangent plane
        of the current unit point, a closed-form 3 x 3 solve, which converges quadratically to a simple solution, also one at
        ``w = 0`` that no dehomogenization reaches.

        Parameters
        ----------
        tables : Float64Array
            Derivative tables (K, 10, 4, 10) of each point's constraints.
        points : Float64Array
            Unit points with shape (K, 4).
        iterations : int
            Number of steps.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            The refined unit points (K, 4), and the largest absolute constraint
            value at each, (K,).
        """
        for _ in range(iterations):
            jacobians, values = FivePointPolynomials._linearized(tables, points)
            # An orthonormal basis of the tangent plane: the last three columns of
            # the Householder reflection that maps the point to the first axis.
            reflectors = points.copy()
            reflectors[:, 0] += np.copysign(1.0, points[:, 0])
            tangents = np.eye(4)[:, 1:] - (
                (2.0 / np.sum(reflectors * reflectors, axis=-1))[:, None, None]
                * reflectors[:, :, np.newaxis]
                * reflectors[:, np.newaxis, 1:]
            )
            projected = jacobians @ tangents
            normal = np.swapaxes(projected, -1, -2) @ projected
            gradient = LinearAlgebra.einsum("kab,ka->kb", projected, values)
            steps, _ = LinearAlgebra.symmetric_solve(normal, -gradient)
            moved = points + LinearAlgebra.einsum("kab,kb->ka", tangents, steps)
            lengths = np.linalg.norm(moved, axis=-1, keepdims=True)
            is_finite = np.all(np.isfinite(moved), axis=-1, keepdims=True)
            points = np.where(
                is_finite, moved / np.where(is_finite, lengths, 1.0), points
            )
        _, values = FivePointPolynomials._linearized(tables, points)
        return (points, np.max(np.abs(values), axis=-1))

    @staticmethod
    def _linearized(
        tables: Float64Array, points: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        quadratic = points[:, _QUADRATIC_LEFT] * points[:, _QUADRATIC_RIGHT]
        jacobians = LinearAlgebra.einsum("kabc,kc->kab", tables, quadratic)
        values = LinearAlgebra.einsum("kab,kb->ka", jacobians, points) / 3.0
        return (jacobians, values)
