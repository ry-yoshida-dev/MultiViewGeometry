from __future__ import annotations

import numpy as np
import numpy.typing as npt
from array_type import IntegerArray


class MeasurementIndexValidator:
    """Validation of the node indices of measurements."""

    @staticmethod
    def validated(
        values: npt.ArrayLike, name: str, bound: int, columns: int | None = None
    ) -> IntegerArray:
        """
        Return a validated int64 copy of indices in [0, bound).

        Parameters
        ----------
        values : array_like
            Indices with shape (E,), or (E, columns) when ``columns`` is given.
            An empty list is accepted for either shape.
        name : str
            Name used in error messages.
        bound : int
            Exclusive upper bound of the indices.
        columns : int, optional
            Required number of columns.

        Raises
        ------
        ValueError
            If the shape differs, a value is not an integer, or an index is out of
            range.
        """
        array = np.asarray(values)
        shape = (len(array),) if columns is None else (len(array), columns)
        if array.size == 0:
            return np.zeros(shape if array.ndim > 0 else (0,), dtype=np.int64)
        if array.shape != shape or array.ndim != (1 if columns is None else 2):
            expected = "(E,)" if columns is None else f"(E, {columns})"
            raise ValueError(
                f"Invalid {name}: must have shape {expected}, got shape {array.shape}."
            )
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers, got {array.dtype}.")
        indices = array.astype(np.int64, copy=True)
        if np.any(indices < 0) or np.any(indices >= bound):
            raise ValueError(f"Invalid {name}: must lie in [0, {bound}).")
        return indices
