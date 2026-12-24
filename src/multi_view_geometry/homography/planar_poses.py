from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra


@dataclass(frozen=True, eq=False)
class PlanarPoses:
    """
    The four splits ``H = R + t n^T`` of each of K calibrated homographies.

    Each split is a relative pose ``X -> R X + t`` from the first camera to the
    second, with the translation in units of the distance of the plane from the
    first camera, and the unit normal ``n`` of the plane ``n . X = 1`` in the first
    camera's frame. The splits come in pairs ``(R, t, n)`` and ``(R, -t, -n)``.

    Attributes
    ----------
    rotations : Float64Array
        Rotations with shape (K, 4, 3, 3).
    translations : Float64Array
        Translations over the plane distance, with shape (K, 4, 3).
    normals : Float64Array
        Unit normals with shape (K, 4, 3).
    """

    rotations: Float64Array
    translations: Float64Array
    normals: Float64Array

    def visible(self, first: Float64Array, second: Float64Array) -> BoolArray:
        """
        Tell which ray pairs see the plane in front of both cameras.

        A first ray meets the plane ``n . X = 1`` at the positive depth
        ``1 / (n . f1)`` if ``n . f1 > 0``. In the second camera's frame the plane is
        ``m . X = 1 + m . t`` with ``m = R n``, met by the second ray in front if
        ``m . f2`` has the sign of ``1 + m . t``. Each ray is tested separately, so
        no triangulation is needed and noise moves only the rays near the horizon
        of the plane.

        Parameters
        ----------
        first, second : Float64Array
            Unit rays with shape (N, 3).

        Returns
        -------
        BoolArray
            Whether each ray pair is seen in front, (K, 4, N).
        """
        moved = np.squeeze(self.rotations @ self.normals[..., np.newaxis], -1)
        distances = 1.0 + LinearAlgebra.dot(moved, self.translations)
        is_first_front = np.greater(self.normals @ first.T, 0.0)
        is_second_front = np.greater(
            (moved @ second.T) * distances[..., np.newaxis], 0.0
        )
        return is_first_front & is_second_front
