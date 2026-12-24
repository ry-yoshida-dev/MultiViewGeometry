from __future__ import annotations

import numpy as np
from array_type import Float64Array

PARALLEL_TOLERANCE = 1e-12


class RayDepths:
    """Depths along two rays of their mutually closest points."""

    @staticmethod
    def closest(
        first_origins: Float64Array,
        first_directions: Float64Array,
        second_origins: Float64Array,
        second_directions: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Find the depths of the closest points of two rays, broadcast over (..., 3).

        Parameters
        ----------
        first_origins, first_directions : Float64Array
            Origins and directions of the first rays, with shape (..., 3).
        second_origins, second_directions : Float64Array
            Origins and directions of the second rays, with shape (..., 3).

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Depths ``s`` and ``u`` with ``first_origins + s * first_directions``
            closest to ``second_origins + u * second_directions``, in units of the
            direction lengths. NaN where the rays are parallel.
        """
        a = np.sum(first_directions * first_directions, axis=-1)
        b = np.sum(first_directions * second_directions, axis=-1)
        c = np.sum(second_directions * second_directions, axis=-1)
        offsets = first_origins - second_origins
        d = np.sum(first_directions * offsets, axis=-1)
        e = np.sum(second_directions * offsets, axis=-1)
        denominators = a * c - b * b
        is_parallel = np.less_equal(denominators, PARALLEL_TOLERANCE * a * c)
        safe = np.where(is_parallel, 1.0, denominators)
        first_depths = np.where(is_parallel, np.nan, (b * e - c * d) / safe)
        second_depths = np.where(is_parallel, np.nan, (a * e - b * d) / safe)
        return (first_depths, second_depths)
