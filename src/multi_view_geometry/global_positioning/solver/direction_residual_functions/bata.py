from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ....linear_algebra import LinearAlgebra
from ..direction_residual_function import DirectionResidualFunction


@dataclass(frozen=True)
class BataDirectionResidualFunction(DirectionResidualFunction):
    """
    ``v − s Δ`` with ``s ≥ 0``.

    The residual of Zhuang, Cheong, and Lee ("Baseline Desensitizing in
    Translation Averaging", CVPR 2018) and of GLOMAP's global positioning. At
    the optimal s its norm is ``sin θ`` for an angle θ below 90 degrees and 1
    beyond, whatever the distance, so far and near measurements count alike.
    Scaling every Δ by α and s by 1/α leaves it unchanged: one scale per
    component is fixed as the gauge.
    """

    @property
    @override
    def is_scale_invariant(self) -> bool:
        return True

    @override
    def residuals(
        self, directions: Float64Array, differences: Float64Array, scales: Float64Array
    ) -> Float64Array:
        return directions - scales[:, np.newaxis] * differences

    @override
    def scale_jacobians(
        self, directions: Float64Array, differences: Float64Array
    ) -> Float64Array:
        return -differences

    @override
    def position_factors(self, scales: Float64Array) -> Float64Array:
        return scales.copy()

    @override
    def optimal_scales(
        self, directions: Float64Array, differences: Float64Array, lower_bound: float
    ) -> Float64Array:
        projections = LinearAlgebra.dot(directions, differences)
        squared = LinearAlgebra.dot(differences, differences)
        ratios = projections / np.where(squared > 0.0, squared, 1.0)
        return np.maximum(np.where(squared > 0.0, ratios, lower_bound), lower_bound)

    @override
    def rescaled(self, scales: Float64Array, factors: Float64Array) -> Float64Array:
        return scales / factors
