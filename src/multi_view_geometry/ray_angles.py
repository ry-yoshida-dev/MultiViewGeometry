from __future__ import annotations

import numpy as np
from array_type import Float64Array

from .linear_algebra import LinearAlgebra


class RayAngles:
    """Angles between observed rays and the directions they should point in."""

    @staticmethod
    def between(observed: Float64Array, expected: Float64Array) -> Float64Array:
        """
        Return the angles in radians between vectors broadcast over (..., 3).

        The angle reaches pi for opposite vectors, so a point behind a camera gets
        a large residual. A zero expected vector gives ``inf``.
        """
        sines = np.linalg.norm(LinearAlgebra.cross(observed, expected), axis=-1)
        cosines = np.sum(observed * expected, axis=-1)
        angles = np.arctan2(sines, cosines)
        is_defined = np.greater(np.linalg.norm(expected, axis=-1), 0.0)
        return np.where(is_defined, angles, np.inf)

    @staticmethod
    def differences(observed: Float64Array, expected: Float64Array) -> Float64Array:
        """
        Return the smooth residual vectors ``unit(expected) - observed`` (..., 3).

        Their norm is ``2 sin(angle / 2)`` for unit observed rays.
        """
        lengths = np.linalg.norm(expected, axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return expected / lengths - observed
