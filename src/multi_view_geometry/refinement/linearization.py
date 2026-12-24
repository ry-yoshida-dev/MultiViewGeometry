from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class Linearization:
    """
    Residuals of one model and their derivatives in its local coordinates.

    Attributes
    ----------
    residuals : Float64Array
        Residual vectors with shape (N, C), one per row.
    jacobians : Float64Array
        Derivatives of the residuals with respect to the D local coordinates of
        the model at zero, with shape (N, C, D).
    """

    residuals: Float64Array
    jacobians: Float64Array
