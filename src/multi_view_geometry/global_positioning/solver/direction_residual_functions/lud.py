from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ....linear_algebra import LinearAlgebra
from ..direction_residual_function import DirectionResidualFunction


@dataclass(frozen=True)
class LudDirectionResidualFunction(DirectionResidualFunction):
    """
    ``Δ − s v`` with ``s ≥ 1``.

    The least unsquared deviations of Özyeşil and Singer ("Robust Camera
    Location Estimation by Convex Programming", CVPR 2015). Linear in the
    positions and scales, so its robust L1 sum is convex and its minimum does
    not depend on the start; the bound on s fixes the scale. Its norm grows with
    the distance, ``|Δ| sin θ``, so far measurements dominate.
    """

    @property
    @override
    def is_scale_invariant(self) -> bool:
        return False

    @override
    def residuals(
        self, directions: Float64Array, differences: Float64Array, scales: Float64Array
    ) -> Float64Array:
        return differences - scales[:, np.newaxis] * directions

    @override
    def scale_jacobians(
        self, directions: Float64Array, differences: Float64Array
    ) -> Float64Array:
        return -directions

    @override
    def position_factors(self, scales: Float64Array) -> Float64Array:
        return np.full_like(scales, -1.0)

    @override
    def optimal_scales(
        self, directions: Float64Array, differences: Float64Array, lower_bound: float
    ) -> Float64Array:
        return np.maximum(LinearAlgebra.dot(directions, differences), lower_bound)

    @override
    def rescaled(self, scales: Float64Array, factors: Float64Array) -> Float64Array:
        return scales * factors
