from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..scaled_robust_kernel import ScaledRobustKernel


@dataclass(frozen=True)
class CauchyRobustKernel(ScaledRobustKernel):
    """
    ``ρ(s) = c² log(1 + s / c²)``.

    Not convex; its influence redescends slowly, so outliers keep a small
    weight. The kernel BATA (Zhuang et al., 2018) reports as best.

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
        return squared_scale * np.log1p(squared_norms / squared_scale)

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        return 1.0 / (1.0 + squared_norms / (self.scale * self.scale))
