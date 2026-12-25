from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ...linear_systems import LinearSystemSolver
from ..block_laplacian import BlockLaplacian
from ..direction_graph import DirectionGraph
from ..direction_residual import DirectionResidual
from ..position_initializer import PositionInitializer

REGULARIZATION = 1e-10
"""
Multiple of each node's weight added to its diagonal block.

It makes the system regular when the measurements are exact, where the true
positions are a null vector of the Laplacian, and changes the solution by a
relative amount of about this size.
"""

L1_SMOOTHING = 1e-3
"""
Distance from a direction's line, in units of the mean distance, below which the
L1 reweighting is quadratic. Not given by BATA; small against the spread of any
usable scene.
"""


@dataclass(frozen=True)
class LinearPositionInitializer(PositionInitializer):
    """
    Positions keeping each difference close to its direction's line, by reweighted linear solves.

    Minimizes ``Σ w |(I − v v^T)(x_b − x_a)|`` subject to the mean projected
    distance ``Σ w v · (x_b − x_a) / Σ w`` being 1: the ShapeFit objective
    (Goldstein et al., 2016), BATA's "revised LUD" convex initialization. Each
    reweighting solves the least-squares form, one linear system with the
    Laplacian of the blocks ``w (I − v v^T)`` and the constraint as its
    right-hand side, scaled; the points, if any, are eliminated as in every
    solver step. The first solve is exact for exact measurements; the
    reweightings by the L1 norm keep outlier directions from dragging the
    start. The scales are those that best fit the positions.

    Parameters
    ----------
    iterations : int
        Reweightings after the first least-squares solve.
    linear_solver : LinearSystemSolver
        Solver of the reduced systems.
    """

    iterations: int
    linear_solver: LinearSystemSolver

    @override
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidual,
        scale_lower_bound: float,
    ) -> tuple[Float64Array, Float64Array]:
        directions = graph.directions
        laplacian = BlockLaplacian.from_graph(graph, self.linear_solver)
        is_fixed = graph.fixed_nodes()
        projectors = (
            np.eye(3) - directions[:, :, np.newaxis] * directions[:, np.newaxis, :]
        )
        weights = graph.weights
        positions = np.zeros((graph.node_count, 3))
        for _ in range(self.iterations + 1):
            positions = self._solve(graph, laplacian, projectors, weights, is_fixed)
            differences = positions[graph.targets] - positions[graph.sources]
            perpendicular = LinearAlgebra.einsum("eij,ej->ei", projectors, differences)
            distances = LinearAlgebra.dot(perpendicular, perpendicular)
            weights = graph.weights / np.sqrt(distances + L1_SMOOTHING**2)
        differences = positions[graph.targets] - positions[graph.sources]
        scales = residual.optimal_scales(directions, differences, scale_lower_bound)
        return (positions, scales)

    @staticmethod
    def _solve(
        graph: DirectionGraph,
        laplacian: BlockLaplacian,
        projectors: Float64Array,
        weights: Float64Array,
        is_fixed: np.ndarray,
    ) -> Float64Array:
        # The minimizer of Σ w |P (x_b − x_a)|² at unit weighted mean distance.
        node_weights = np.bincount(
            graph.sources, weights, graph.node_count
        ) + np.bincount(graph.targets, weights, graph.node_count)
        weighted = weights[:, np.newaxis] * graph.directions
        sides = np.zeros((graph.node_count, 3))
        np.add.at(sides, graph.targets, weighted)
        np.subtract.at(sides, graph.sources, weighted)
        positions = laplacian.solve(
            weights[:, np.newaxis, np.newaxis] * projectors,
            REGULARIZATION * node_weights,
            sides,
            is_fixed,
        ).values
        differences = positions[graph.targets] - positions[graph.sources]
        depth = float(
            np.sum(weights * LinearAlgebra.dot(graph.directions, differences))
        )
        if depth > 0.0 and np.isfinite(depth):
            positions *= float(np.sum(weights)) / depth
        return positions
