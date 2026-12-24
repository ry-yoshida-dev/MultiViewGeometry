from __future__ import annotations

import numpy as np
from array_type import Float64Array

from .linear_algebra import LinearAlgebra

PARAMETER_COUNT = 12
_SMALL_ANGLE = 1e-4


class PoseParameters:
    """
    Poses as flat parameter rows ``[R.ravel(), t]`` with shape (..., 12).

    A pose maps a point ``x`` to ``R @ x + t``.
    """

    @staticmethod
    def pack(rotations: Float64Array, translations: Float64Array) -> Float64Array:
        """Stack rotations (..., 3, 3) and translations (..., 3) into rows (..., 12)."""
        flat = rotations.reshape(*LinearAlgebra.leading_shape(rotations, 2), 9)
        return np.concatenate([flat, translations], axis=-1)

    @staticmethod
    def rotations(parameters: Float64Array) -> Float64Array:
        """Return the rotation matrices, with shape (..., 3, 3)."""
        leading = LinearAlgebra.leading_shape(parameters, 1)
        return parameters[..., :9].reshape(*leading, 3, 3)

    @staticmethod
    def translations(parameters: Float64Array) -> Float64Array:
        """Return the translations, with shape (..., 3)."""
        return parameters[..., 9:]

    @staticmethod
    def rotated(
        parameters: Float64Array, rotation_vectors: Float64Array
    ) -> Float64Array:
        """
        Rotate the pose's target frame by small rotations.

        Parameters
        ----------
        parameters : Float64Array
            One pose with shape (12,).
        rotation_vectors : Float64Array
            Rotation vectors with shape (S, 3) applied on the left of R.

        Returns
        -------
        Float64Array
            Rotations ``exp(w) @ R`` with shape (S, 3, 3).
        """
        increments = PoseParameters.exponentials(rotation_vectors)
        return increments @ PoseParameters.rotations(parameters)

    @staticmethod
    def exponentials(rotation_vectors: Float64Array) -> Float64Array:
        """
        Return the rotation matrices of rotation vectors (..., 3), shape (..., 3, 3).

        Rodrigues' formula ``I + a [w]x + b [w]x^2`` with ``a = sin(t) / t`` and
        ``b = (1 - cos(t)) / t^2`` for the angle ``t``, both written with the half
        angle, ``b = 2 sin^2(t / 2) / t^2``, and by their series below a small
        angle, so that small steps keep full precision.
        """
        squared = np.sum(rotation_vectors * rotation_vectors, axis=-1)
        angles = np.sqrt(squared)
        is_small = np.less(angles, _SMALL_ANGLE)
        safe = np.where(is_small, 1.0, angles)
        half_sines = np.sin(0.5 * safe)
        first = np.where(is_small, 1.0 - squared / 6.0, np.sin(safe) / safe)
        second = np.where(
            is_small,
            0.5 - squared / 24.0,
            2.0 * half_sines * half_sines / (safe * safe),
        )
        generators = LinearAlgebra.cross_matrices(rotation_vectors)
        return (
            np.eye(3)
            + first[..., np.newaxis, np.newaxis] * generators
            + second[..., np.newaxis, np.newaxis] * (generators @ generators)
        )

    @staticmethod
    def transformed(parameters: Float64Array, points: Float64Array) -> Float64Array:
        """Return ``R @ x + t`` for poses (K, 12) and points (N, 3), shape (K, N, 3)."""
        rotations = PoseParameters.rotations(parameters)
        translations = PoseParameters.translations(parameters)
        return points @ np.swapaxes(rotations, -1, -2) + translations[..., None, :]
