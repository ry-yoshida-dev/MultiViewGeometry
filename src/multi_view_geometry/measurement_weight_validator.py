from __future__ import annotations

import numpy as np
import numpy.typing as npt
from array_type import Float64Array


class MeasurementWeightValidator:
    """Validation of the positive weights of measurements."""

    @staticmethod
    def validated(values: npt.ArrayLike | None, count: int) -> Float64Array:
        """
        Return a float64 copy of positive weights with shape (count,), or ones when None.

        Raises
        ------
        ValueError
            If the weights do not have shape (count,) or are not positive and finite.
        """
        if values is None:
            return np.ones(count)
        weights = np.array(values, dtype=np.float64, copy=True)
        if weights.shape != (count,):
            raise ValueError(
                f"Invalid weights: must have shape ({count},), got shape {weights.shape}."
            )
        if not (np.all(np.isfinite(weights)) and np.all(weights > 0.0)):
            raise ValueError("Invalid weights: must be positive and finite.")
        return weights
