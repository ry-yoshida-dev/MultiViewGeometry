from __future__ import annotations

import numpy as np
import numpy.typing as npt
from array_type import Float64Array


class DirectionNormalizer:
    """Validation of arrays of 3D vectors and their scaling to unit length."""

    @staticmethod
    def vectors(
        values: npt.ArrayLike, name: str, count: int | None = None
    ) -> Float64Array:
        """
        Return a float64 copy of finite 3D vectors with shape (N, 3).

        Parameters
        ----------
        values : array_like
            Vectors with shape (N, 3).
        name : str
            Name used in error messages.
        count : int, optional
            Required number of vectors N.

        Raises
        ------
        ValueError
            If the shape is not (N, 3), the count differs, or a value is not finite.
        """
        array = np.array(values, dtype=np.float64, copy=True)
        if array.ndim != 2 or array.shape[-1] != 3:
            raise ValueError(
                f"Invalid {name}: must have shape (N, 3), got shape {array.shape}."
            )
        if count is not None and len(array) != count:
            raise ValueError(
                f"Invalid {name}: must have {count} rows to match, got {len(array)}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid {name}: must be finite.")
        return array

    @staticmethod
    def unit(
        values: npt.ArrayLike, name: str, count: int | None = None
    ) -> Float64Array:
        """
        Return finite non-zero 3D vectors scaled to unit length, with shape (N, 3).

        Raises
        ------
        ValueError
            As :meth:`vectors`, or if a vector is zero.
        """
        array = DirectionNormalizer.vectors(values, name, count)
        lengths = np.linalg.norm(array, axis=-1, keepdims=True)
        if np.any(np.equal(lengths, 0.0)):
            raise ValueError(f"Invalid {name}: must not be zero vectors.")
        return array / lengths
