from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..direction_graph import DirectionGraph
from ..direction_residual import DirectionResidual
from ..position_initializer import PositionInitializer


@dataclass(frozen=True)
class RandomPositionInitializer(PositionInitializer):
    """
    Positions drawn uniformly from a cube, as GLOMAP starts its global positioning.

    Scale-invariant residuals start with unit scales, as in GLOMAP; the others
    with the scales that best fit the drawn positions.

    Parameters
    ----------
    extent : float
        Half-width of the cube.
    seed : int
        Seed of the draw.
    """

    extent: float
    seed: int

    @override
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidual,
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
