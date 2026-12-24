from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..sample_triangles import FIRST_VERTICES, SECOND_VERTICES, SampleTriangles
from ..triangle_depth_solver import TriangleDepthSolver

_CUBIC_NEWTON_ITERATIONS = 2
# Rows of the three 2 x 3 minors whose cross products give a null vector.
_FIRST_ROWS = [0, 0, 1]
_SECOND_ROWS = [1, 2, 2]


@dataclass(frozen=True)
class LambdaTwistTriangleDepthSolver(TriangleDepthSolver):
    """
    Lambda Twist (Persson and Nordberg, 2018), batched.

    With the quadratic forms ``Q_ij`` of the three sides, ``D1 = a23 Q12 - a12 Q23``
    and ``D2 = a23 Q13 - a13 Q23`` vanish at the solution depths whatever their
    scale. A real root of the homogeneous cubic ``det(tau D1 + sigma D2) = 0``, the
    one where it is steepest, makes the pencil degenerate: of rank two, with
    eigenvalues of opposite sign, so that its zero set is a pair of planes through
    the origin. Each plane meets the cone ``a13 Q12 - a12 Q13 = 0`` in two
    directions, scaled by the sum of the three equations.

    The cubic coefficients are written with ``1 - c^2`` and ``1 - c12 c13 c23``
    expanded in the squared chords, which keeps their precision for nearly parallel
    rays. The cubic is dehomogenized by its larger extreme coefficient, and every
    quadratic is solved in homogeneous form, so a vanishing leading coefficient
    moves a root to infinity instead of losing the others.
    """

    @override
    def depths(self, triangles: SampleTriangles) -> Float64Array:
        """Return four candidate depth triples per triangle, (B, 4, 3)."""
        c12, c13, c23 = LinearAlgebra.components(triangles.cosines)
        a12, a13, a23 = LinearAlgebra.components(triangles.squared_sides)
        chords = triangles.chords
        s12, s13, s23 = LinearAlgebra.components(chords - 0.25 * chords * chords)
        x, y, z = LinearAlgebra.components(0.5 * chords)
        # 1 - c12 c13 c23 with c = 1 - s / 2.
        twist = x + y + z - x * y - x * z - y * z + x * y * z
        k3 = a13 * (a23 * s13 - a13 * s23)
        k2 = (
            -(2.0 * a12 + a13) * a13 * s23
            + (a12 - a23) * a23 * s13
            + 2.0 * a13 * a23 * twist
        )
        k1 = (
            -(a12 + 2.0 * a13) * a12 * s23
            + (a13 - a23) * a23 * s12
            + 2.0 * a12 * a23 * twist
        )
        k0 = a12 * (a23 * s12 - a12 * s23)
        sigmas, taus = self._cubic_root(k3, k2, k1, k0)
        # Entries 00, 01, 02, 11, 12, 22 of the degenerate pencil tau D1 + sigma D2.
        pencil = np.stack(
            [
                a23 * (taus + sigmas),
                -a23 * c12 * taus,
                -a23 * c13 * sigmas,
                (a23 - a12) * taus - a13 * sigmas,
                c23 * (a12 * taus + a13 * sigmas),
                (a23 - a13) * sigmas - a12 * taus,
            ],
            axis=-1,
        )
        pencil /= np.max(np.abs(pencil), axis=-1, keepdims=True)
        values, vectors = self._eigenpairs(pencil)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.sqrt(np.maximum(-values[:, 1] / values[:, 0], 0.0))
        offsets = ratios[:, np.newaxis, np.newaxis] * vectors[:, np.newaxis, 1]
        normals = vectors[:, np.newaxis, 0] + np.stack(
            [-offsets[:, 0], offsets[:, 0]], 1
        )
        cone = np.stack(
            [a13 - a12, -a13 * c12, a12 * c13, a13, np.zeros_like(a13), -a12], axis=-1
        )
        directions = self._cone_directions(normals, cone[:, np.newaxis])
        return self._scaled(directions.reshape(-1, 4, 3), triangles)

    @staticmethod
    def _cubic_root(
        k3: Float64Array, k2: Float64Array, k1: Float64Array, k0: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        # The steepest real root (sigma, tau) of k3 s^3 + k2 s^2 t + k1 s t^2 + k0 t^3,
        # dehomogenized by the larger of k3 and k0, on the unit circle.
        is_forward = np.greater_equal(np.abs(k3), np.abs(k0))
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1.0 / np.where(is_forward, k3, k0)
            b = np.where(is_forward, k2, k1) * inverse
            c = np.where(is_forward, k1, k2) * inverse
            d = np.where(is_forward, k0, k3) * inverse
        roots = LambdaTwistTriangleDepthSolver._steepest_root(b, c, d)
        sigmas = np.where(is_forward, roots, 1.0)
        taus = np.where(is_forward, 1.0, roots)
        norms = np.hypot(sigmas, taus)
        return (sigmas / norms, taus / norms)

    @staticmethod
    def _steepest_root(
        b: Float64Array, c: Float64Array, d: Float64Array
    ) -> Float64Array:
        # The real root of x^3 + b x^2 + c x + d with the steepest slope, in closed
        # form (Cardano for one real root, Viete's trigonometric form for three) and
        # polished by Newton's method.
        shift = b / 3.0
        p = c - b * shift
        q = d - shift * (c - 2.0 * shift * shift)
        half = 0.5 * q
        third = p / 3.0
        discriminants = half * half + third * third * third
        with np.errstate(divide="ignore", invalid="ignore"):
            magnitudes = np.cbrt(np.abs(half) + np.sqrt(np.maximum(discriminants, 0.0)))
            single = -np.copysign(magnitudes, q)
            single -= np.where(np.equal(single, 0.0), 0.0, third / single)
            radii = 2.0 * np.sqrt(np.maximum(-third, 0.0))
            angles = (
                np.arccos(
                    np.clip(
                        q / np.where(np.equal(p, 0.0), 1.0, third * radii), -1.0, 1.0
                    )
                )
                / 3.0
            )
        extremes = radii[:, np.newaxis] * np.cos(
            angles[:, np.newaxis] - np.array([0.0, 4.0 * np.pi / 3.0])
        )
        extremes -= shift[:, np.newaxis]
        slopes = np.abs((3.0 * extremes + 2.0 * b[:, None]) * extremes + c[:, None])
        steepest = np.where(
            np.greater_equal(slopes[:, 0], slopes[:, 1]), extremes[:, 0], extremes[:, 1]
        )
        roots = np.where(np.greater(discriminants, 0.0), single - shift, steepest)
        for _ in range(_CUBIC_NEWTON_ITERATIONS):
            values = ((roots + b) * roots + c) * roots + d
            slope = (3.0 * roots + 2.0 * b) * roots + c
            with np.errstate(divide="ignore", invalid="ignore"):
                steps = values / slope
            roots = roots - np.where(np.isfinite(steps), steps, 0.0)
        return roots

    @staticmethod
    def _eigenpairs(pencil: Float64Array) -> tuple[Float64Array, Float64Array]:
        # The two non-zero eigenvalues (B, 2) of a symmetric matrix of rank two, the
        # larger in magnitude first, and their unit eigenvectors (B, 2, 3).
        p00, p01, p02, p11, p12, p22 = LinearAlgebra.components(pencil)
        trace = p00 + p11 + p22
        minors = p00 * p11 - p01 * p01 + p00 * p22 - p02 * p02 + p11 * p22 - p12 * p12
        root = np.sqrt(np.maximum(trace * trace - 4.0 * minors, 0.0))
        larger = 0.5 * (trace + np.copysign(root, trace))
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.stack([larger, minors / larger], axis=-1)
        # Rows of pencil - value I; the longest cross product of two is the null
        # vector.
        shifted = np.empty((*values.shape, 3, 3))
        shifted[..., 0, 0] = p00[:, None] - values
        shifted[..., 1, 1] = p11[:, None] - values
        shifted[..., 2, 2] = p22[:, None] - values
        shifted[..., 0, 1] = shifted[..., 1, 0] = p01[:, None]
        shifted[..., 0, 2] = shifted[..., 2, 0] = p02[:, None]
        shifted[..., 1, 2] = shifted[..., 2, 1] = p12[:, None]
        crosses = LinearAlgebra.cross(
            shifted[..., _FIRST_ROWS, :], shifted[..., _SECOND_ROWS, :]
        )
        lengths = LinearAlgebra.norms(crosses)
        longest = np.argmax(lengths, axis=-1)[..., np.newaxis]
        vectors = np.take_along_axis(crosses, longest[..., np.newaxis], axis=-2)[
            ..., 0, :
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            vectors /= np.take_along_axis(lengths, longest, axis=-1)
        return (values, vectors)

    @staticmethod
    def _cone_directions(normals: Float64Array, cone: Float64Array) -> Float64Array:
        # The two directions (..., 2, 3) on each plane through the origin normal to
        # a normal (..., 3) where the quadratic form of the cone vanishes.
        axis = np.argmin(np.abs(normals), axis=-1)
        first = LinearAlgebra.cross(normals, np.eye(3)[axis])
        second = LinearAlgebra.cross(normals, first)
        mapped_first = LambdaTwistTriangleDepthSolver._applied(cone, first)
        first_first = LinearAlgebra.dot(first, mapped_first)
        first_second = LinearAlgebra.dot(second, mapped_first)
        second_second = LinearAlgebra.dot(
            second, LambdaTwistTriangleDepthSolver._applied(cone, second)
        )
        discriminants = first_second * first_second - first_first * second_second
        with np.errstate(invalid="ignore"):
            pivots = -(first_second + np.copysign(np.sqrt(discriminants), first_second))
        # The homogeneous roots (alpha, beta) of the binary quadratic form.
        alphas = np.stack([pivots, second_second], axis=-1)
        betas = np.stack([first_first, pivots], axis=-1)
        directions = (
            alphas[..., np.newaxis] * first[..., np.newaxis, :]
            + betas[..., np.newaxis] * second[..., np.newaxis, :]
        )
        is_real = np.greater_equal(discriminants, 0.0)[..., np.newaxis, np.newaxis]
        return np.where(is_real, directions, np.nan)

    @staticmethod
    def _applied(matrices: Float64Array, vectors: Float64Array) -> Float64Array:
        # Symmetric matrices given by entries 00, 01, 02, 11, 12, 22 applied to vectors.
        m00, m01, m02, m11, m12, m22 = LinearAlgebra.components(matrices)
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        return np.stack(
            [
                m00 * x + m01 * y + m02 * z,
                m01 * x + m11 * y + m12 * z,
                m02 * x + m12 * y + m22 * z,
            ],
            axis=-1,
        )

    @staticmethod
    def _scaled(directions: Float64Array, triangles: SampleTriangles) -> Float64Array:
        # Scale directions (B, 4, 3) to depths satisfying the summed equations, with
        # the sum written by chords, and keep those in front of the camera.
        first = directions[..., FIRST_VERTICES]
        second = directions[..., SECOND_VERTICES]
        differences = first - second
        totals = np.sum(
            differences * differences
            + triangles.chords[:, np.newaxis] * first * second,
            axis=-1,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            scales = np.sqrt(
                np.sum(triangles.squared_sides, axis=-1)[:, np.newaxis] / totals
            )
        depths = (
            directions * np.copysign(scales, np.sum(directions, axis=-1))[..., None]
        )
        is_front = np.all(np.greater(depths, 0.0), axis=-1, keepdims=True)
        return np.where(is_front, depths, np.nan)
