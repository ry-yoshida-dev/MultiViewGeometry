from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..scaled_robust_kernel import ScaledRobustKernel


@dataclass(frozen=True)
class HuberRobustKernel(ScaledRobustKernel):
    """
    ``ρ(s) = s`` up to ``c²`` and ``2c√s − c²`` beyond.

    Convex, quadratic for inliers and linear for outliers, so it never ignores
    an observation. The kernel of GLOMAP's global positioning.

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
        squared_scale = self.scale * self.scale
        roots = np.sqrt(np.maximum(squared_norms, squared_scale))
        return np.where(
            squared_norms <= squared_scale,
            squared_norms,
            2.0 * self.scale * roots - squared_scale,
        )

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        squared_scale = self.scale * self.scale
        roots = np.sqrt(np.maximum(squared_norms, squared_scale))
        return np.where(squared_norms <= squared_scale, 1.0, self.scale / roots)
