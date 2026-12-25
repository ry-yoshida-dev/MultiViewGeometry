from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..scaled_robust_kernel import ScaledRobustKernel


@dataclass(frozen=True)
class SoftL1RobustKernel(ScaledRobustKernel):
    """
    ``ρ(s) = 2c² (√(1 + s / c²) − 1)``: a smooth L1 norm.

    Convex and linear in the residual beyond c. With a small width it is the
    least unsquared deviations of Özyeşil and Singer (2015), whose reweighting
    ``(|r|² + δ)^(-1/2)`` it equals up to a constant for ``δ = c²``.

    Parameters
    ----------
    scale : float
        Positive width c, in the units of the residual.
    """

    @property
    @override
    def is_convex(self) -> bool:
        return True

    @override
    def costs(self, squared_norms: Float64Array) -> Float64Array:
        ratios = squared_norms / (self.scale * self.scale)
        # 2 c² (√(1 + x) − 1) written as 2 c² x / (√(1 + x) + 1) without cancellation.
        return 2.0 * squared_norms / (np.sqrt(1.0 + ratios) + 1.0)

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        return 1.0 / np.sqrt(1.0 + squared_norms / (self.scale * self.scale))
