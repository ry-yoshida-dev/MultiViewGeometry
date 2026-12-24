from __future__ import annotations

import numpy as np
from array_type import Float64Array

from .linear_algebra import LinearAlgebra


class RayAngles:
    """Angles between observed rays and the directions they should point in."""

    @staticmethod
    def between(observed: Float64Array, expected: Float64Array) -> Float64Array:
        """
        Return the angles in radians between unit observed rays and expected vectors.

        The angle follows from the chord between the two unit vectors as
        ``2 asin(|unit(expected) - observed| / 2)``, which is exact down to the
        smallest angles and cheaper than ``atan2`` of a cross product. It reaches pi
        for opposite vectors, so a point behind a camera gets a large residual. A zero
        expected vector gives ``inf``.

        Parameters
        ----------
        observed : Float64Array
            Unit vectors broadcast against ``expected`` over (..., 3).
        expected : Float64Array
            Vectors of any length with shape (..., 3).

        Returns
        -------
        Float64Array
            Angles with the broadcast shape (...,).
        """
        lengths = LinearAlgebra.norms(expected)
        is_defined = np.greater(lengths, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            chords = LinearAlgebra.norms(expected / lengths[..., np.newaxis] - observed)
        angles = 2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))
        return np.where(is_defined, angles, np.inf)

    @staticmethod
    def differences(observed: Float64Array, expected: Float64Array) -> Float64Array:
        """
        Return the smooth residual vectors ``unit(expected) - observed`` (..., 3).

        Their norm is ``2 sin(angle / 2)`` for unit observed rays.
        """
        lengths = LinearAlgebra.norms(expected)[..., np.newaxis]
        with np.errstate(divide="ignore", invalid="ignore"):
            return expected / lengths - observed
