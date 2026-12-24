from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array

from ..sample_triangles import SampleTriangles
from ..triangle_depth_solver import TriangleDepthSolver

# Eigenvalues within this relative distance of the real axis are kept as candidate
# roots; the depth refinement and verification decide afterwards.
_IMAGINARY_TOLERANCE = 1e-4


@dataclass(frozen=True)
class GrunertTriangleDepthSolver(TriangleDepthSolver):
    """
    Grunert's solution (1841), as presented by Haralick et al. (1994), batched.

    With ``u = l2 / l1`` and ``v = l3 / l1``, eliminating ``u`` leaves a quartic in
    ``v``, which gives ``l1`` and ``l3``; ``l2`` follows from the side (1, 2). Its roots are the eigenvalues of a companion matrix, of the quartic
    itself when its leading coefficient dominates the constant one and of the
    reversed quartic otherwise, so a vanishing leading coefficient sends one root to
    infinity instead of losing all four. Nearly real eigenvalues are kept for the
    refinement to decide, one per complex pair.
    """

    @override
    def depths(self, triangles: SampleTriangles) -> Float64Array:
        """Return four candidate depth triples per triangle, (B, 4, 3)."""
        cosines = triangles.cosines
        cos_gamma: Float64Array = cosines[:, 0]
        cos_beta: Float64Array = cosines[:, 1]
        cos_alpha: Float64Array = cosines[:, 2]
        sides = triangles.squared_sides
        c2: Float64Array = sides[:, 0]
        b2: Float64Array = sides[:, 1]
        a2: Float64Array = sides[:, 2]
        coefficients = self._quartic(a2, b2, c2, cos_alpha, cos_beta, cos_gamma)
        roots, is_real = self._roots(coefficients)
        with np.errstate(divide="ignore", invalid="ignore"):
            first = np.sqrt(
                b2[:, np.newaxis] / (1.0 + roots**2 - 2.0 * roots * cos_beta[:, None])
            )
        third = roots * first
        # The second depth solves side (1, 2) given the first, a quadratic whose
        # discriminant a12 - l1^2 (1 - c12^2) is written with the squared chord;
        # side (2, 3) chooses between its roots. Haralick's rational formula for
        # the ratio l2 / l1 cancels catastrophically for nearly parallel rays.
        chords: Float64Array = triangles.chords[:, np.newaxis, 0]
        sines = chords - 0.25 * chords * chords
        spread = np.sqrt(np.maximum(c2[:, None] - first * first * sines, 0.0))
        centers = cos_gamma[:, np.newaxis] * first
        seconds = np.stack([centers + spread, centers - spread], axis=-1)
        mismatch = np.abs(
            seconds**2
            + (third**2)[..., np.newaxis]
            - 2.0 * (cos_alpha[:, None] * third)[..., np.newaxis] * seconds
            - a2[:, np.newaxis, np.newaxis]
        )
        choice = np.argmin(np.where(np.isfinite(mismatch), mismatch, np.inf), axis=-1)
        chosen = np.take_along_axis(seconds, choice[..., np.newaxis], axis=-1)
        second: Float64Array = chosen[..., 0]
        depths = np.stack([first, second, third], axis=-1)
        return np.where(is_real[..., np.newaxis], depths, np.nan)

    @staticmethod
    def _quartic(
        a2: Float64Array,
        b2: Float64Array,
        c2: Float64Array,
        cos_alpha: Float64Array,
        cos_beta: Float64Array,
        cos_gamma: Float64Array,
    ) -> Float64Array:
        # Coefficients of the quartic in v, highest degree first, (B, 5).
        difference = (a2 - c2) / b2
        total = (a2 + c2) / b2
        a_ratio = a2 / b2
        c_ratio = c2 / b2
        b_minus_c = (b2 - c2) / b2
        b_minus_a = (b2 - a2) / b2
        alpha2, beta2, gamma2 = cos_alpha**2, cos_beta**2, cos_gamma**2
        degree4 = (difference - 1.0) ** 2 - 4.0 * c_ratio * alpha2
        degree3 = 4.0 * (
            difference * (1.0 - difference) * cos_beta
            - (1.0 - total) * cos_alpha * cos_gamma
            + 2.0 * c_ratio * alpha2 * cos_beta
        )
        degree2 = 2.0 * (
            difference**2
            - 1.0
            + 2.0 * difference**2 * beta2
            + 2.0 * b_minus_c * alpha2
            - 4.0 * total * cos_alpha * cos_beta * cos_gamma
            + 2.0 * b_minus_a * gamma2
        )
        degree1 = 4.0 * (
            -difference * (1.0 + difference) * cos_beta
            + 2.0 * a_ratio * gamma2 * cos_beta
            - (1.0 - total) * cos_alpha * cos_gamma
        )
        degree0 = (1.0 + difference) ** 2 - 4.0 * a_ratio * gamma2
        return np.stack([degree4, degree3, degree2, degree1, degree0], axis=-1)

    @staticmethod
    def _roots(coefficients: Float64Array) -> tuple[Float64Array, BoolArray]:
        # Nearly real roots (B, 4) and whether each is one.
        is_forward = np.greater_equal(
            np.abs(coefficients[:, 0]), np.abs(coefficients[:, 4])
        )
        ordered = np.where(
            is_forward[:, np.newaxis], coefficients, coefficients[:, ::-1]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            monic = ordered[:, 1:] / ordered[:, :1]
        companion = np.zeros((len(coefficients), 4, 4))
        companion[:, 0] = -np.where(np.isfinite(monic), monic, 0.0)
        companion[:, [1, 2, 3], [0, 1, 2]] = 1.0
        eigenvalues = np.linalg.eigvals(companion)
        # Of a complex pair only one member is kept.
        is_real = np.greater_equal(eigenvalues.imag, 0.0) & np.less_equal(
            eigenvalues.imag,
            _IMAGINARY_TOLERANCE * np.maximum(1.0, np.abs(eigenvalues.real)),
        )
        is_real &= np.all(np.isfinite(monic), axis=-1)[:, np.newaxis]
        with np.errstate(divide="ignore"):
            roots = np.where(
                is_forward[:, np.newaxis], eigenvalues.real, 1.0 / eigenvalues.real
            )
        return (roots, is_real & np.isfinite(roots))
