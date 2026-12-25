from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Float64Array

from ..scaled_robust_kernel import ScaledRobustKernel


@dataclass(frozen=True)
class GemanMcClureRobustKernel(ScaledRobustKernel):
    """
    ``ρ(s) = s c² / (s + c²)``.

    Bounded, so an outlier's cost saturates and its weight ``c⁴ / (s + c²)²``
    falls quickly to zero. The most robust, and the most dependent on a good
    start; the kernel of the rotation averaging of Chatterjee and Govindu (2018)
    and GLOMAP.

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
        return squared_norms * squared_scale / (squared_norms + squared_scale)

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        ratios = 1.0 + squared_norms / (self.scale * self.scale)
        return 1.0 / (ratios * ratios)
