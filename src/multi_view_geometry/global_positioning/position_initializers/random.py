from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..direction_graph import DirectionGraph
from ..position_initializer import PositionInitializer
from ..solver.direction_residual_function import DirectionResidualFunction


@dataclass(frozen=True)
class RandomPositionInitializer(PositionInitializer):
    """
    Positions drawn uniformly from a cube, as GLOMAP starts its global positioning.

    Scale-invariant residuals start with unit scales, as in GLOMAP; the others
    with the scales that best fit the drawn positions.

    Parameters
    ----------
    extent : float, default 100
        Half-width of the cube. GLOMAP's ``100 * RandVector3d(-1, 1)``.
    seed : int, default 1
        Seed of the draw. GLOMAP's ``seed``.

    Raises
    ------
    ValueError
        If the extent is not positive and finite.
    """

    extent: float = 100.0
    seed: int = 1

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (math.isfinite(self.extent) and self.extent > 0.0):
            raise ValueError(
                f"Invalid extent: must be positive and finite, got {self.extent}."
            )

    @override
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidualFunction,
        scale_lower_bound: float,
    ) -> tuple[Float64Array, Float64Array]:
        generator = np.random.default_rng(self.seed)
        positions = generator.uniform(-self.extent, self.extent, (graph.node_count, 3))
        if residual.is_scale_invariant:
            return (positions, np.ones(graph.count))
        differences = positions[graph.targets] - positions[graph.sources]
        scales = residual.optimal_scales(
            graph.directions, differences, scale_lower_bound
        )
        return (positions, scales)
