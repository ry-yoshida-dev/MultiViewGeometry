from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..robust_kernel import RobustKernel


@dataclass(frozen=True)
class SquaredRobustKernel(RobustKernel):
    """
    ``ρ(s) = s``: plain least squares.

    Optimal for Gaussian noise and broken by a single gross outlier.
    """

    @property
    @override
    def is_convex(self) -> bool:
        return True

    @property
    @override
    def is_robust(self) -> bool:
        return False

    @override
    def costs(self, squared_norms: Float64Array) -> Float64Array:
        return squared_norms.copy()

    @override
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        return np.ones_like(squared_norms)
