from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..scaled_robust_kernel import ScaledRobustKernel


@dataclass(frozen=True)
class HalfNormRobustKernel(ScaledRobustKernel):
    """
    ``ρ(s) = 4c² ((1 + s / c²)^(1/4) − 1)``: a smooth ℓ½ norm.

    Grows as ``4 c^(3/2) |r|^(1/2)`` beyond c, so it is not convex and gives
    outliers less weight than L1. Its weight ``(1 + s / c²)^(-3/4)`` is the
    ``HALF_NORM`` reweighting ``|r|^(-3/2)`` of GLOMAP's rotation averaging
    (Chatterjee and Govindu, 2018) made finite at zero.

    Parameters
    ----------
    scale : float
        Positive width c, in the units of the residual.
    """

    @property
    @override
    def is_convex(self) -> bool:
        return False

    @override
    def costs(self, squared_norms: Float64Array) -> Float64Array:
        squared_scale = self.scale * self.scale
        return (
            4.0
            * squared_scale
            * np.expm1(0.25 * np.log1p(squared_norms / squared_scale))
        )

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        return np.power(1.0 + squared_norms / (self.scale * self.scale), -0.75)
