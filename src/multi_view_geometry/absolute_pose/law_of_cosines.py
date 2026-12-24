from __future__ import annotations

import numpy as np
from array_type import Float64Array

from .sample_triangles import FIRST_VERTICES, SECOND_VERTICES

# Summed absolute residuals, relative to the longest squared side, at which the
# depths are converged to rounding.
_CONVERGED = 1e-15


class LawOfCosines:
    """
    The three equations between the depths of a triangle's vertices and its sides.

    For each side ``(i, j)``: ``(l_i - l_j)^2 + s_ij l_i l_j - a_ij = 0``, written
    with the squared chord ``s_ij`` between the rays so that nearly parallel rays,
    as in a narrow field of view, lose no precision.
    """

    @staticmethod
    def residuals(
        depths: Float64Array, chords: Float64Array, squared_sides: Float64Array
    ) -> Float64Array:
        """
        Return the residuals of the equations, broadcast over (..., 3).

        Parameters
        ----------
        depths : Float64Array
            Depths ``(l_1, l_2, l_3)`` with shape (..., 3).
        chords, squared_sides : Float64Array
            Squared chords and squared sides in the order (1, 2), (1, 3), (2, 3).
        """
        first = depths[..., FIRST_VERTICES]
        second = depths[..., SECOND_VERTICES]
        differences = first - second
        return differences * differences + chords * first * second - squared_sides

    @staticmethod
    def refined(
        depths: Float64Array,
        chords: Float64Array,
        squared_sides: Float64Array,
        iterations: int,
    ) -> Float64Array:
        """
        Refine depths by Newton's method on the three equations.

        The 3 x 3 Jacobian has one zero per row and is inverted by its adjugate.
        Full steps are taken, since in ill-conditioned triangles the first step may
        raise the residuals on its way into the quadratic basin, and the depths
        with the smallest residuals met are returned.

        Parameters
        ----------
        depths : Float64Array
            Starting depths with shape (..., 3).
        chords, squared_sides : Float64Array
            Squared chords and squared sides, broadcast against the depths.
        iterations : int
            Largest number of Newton steps; fewer are taken once every candidate
            is converged to rounding.

        Returns
        -------
        Float64Array
            Refined depths with the shape of ``depths``.
        """
        residuals = LawOfCosines.residuals(depths, chords, squared_sides)
        best = depths
        best_errors = np.sum(np.abs(residuals), axis=-1)
        # Rounding bounds the residuals near a few ulps of the longest side; once
        # every candidate is there, further steps cannot improve it.
        tolerances = _CONVERGED * np.max(squared_sides, axis=-1)
        for _ in range(iterations):
            if not bool(np.any(best_errors > tolerances)):
                break
            first = depths[..., 0]
            second = depths[..., 1]
            third = depths[..., 2]
            first_by_first = 2.0 * (first - second) + chords[..., 0] * second
            first_by_second = 2.0 * (second - first) + chords[..., 0] * first
            second_by_first = 2.0 * (first - third) + chords[..., 1] * third
            second_by_third = 2.0 * (third - first) + chords[..., 1] * first
            third_by_second = 2.0 * (second - third) + chords[..., 2] * third
            third_by_third = 2.0 * (third - second) + chords[..., 2] * second
            r1, r2, r3 = residuals[..., 0], residuals[..., 1], residuals[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                inverse = 1.0 / (
                    -first_by_first * second_by_third * third_by_second
                    - first_by_second * second_by_first * third_by_third
                )
                steps = np.empty_like(depths)
                steps[..., 0] = (
                    -second_by_third * third_by_second * r1
                    - first_by_second * third_by_third * r2
                    + first_by_second * second_by_third * r3
                )
                steps[..., 1] = (
                    -second_by_first * third_by_third * r1
                    + first_by_first * third_by_third * r2
                    - first_by_first * second_by_third * r3
                )
                steps[..., 2] = (
                    second_by_first * third_by_second * r1
                    - first_by_first * third_by_second * r2
                    - first_by_second * second_by_first * r3
                )
                steps *= inverse[..., np.newaxis]
            moved = depths - steps
            is_finite = np.all(np.isfinite(moved), axis=-1)
            depths = np.where(is_finite[..., np.newaxis], moved, depths)
            residuals = LawOfCosines.residuals(depths, chords, squared_sides)
            errors = np.sum(np.abs(residuals), axis=-1)
            is_better = np.less(errors, best_errors)
            best = np.where(is_better[..., np.newaxis], depths, best)
            best_errors = np.where(is_better, errors, best_errors)
        return best
