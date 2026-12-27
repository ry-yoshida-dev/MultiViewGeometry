from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array

from ...linear_algebra import LinearAlgebra
from ...linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..direction_graph import DirectionGraph
from ..position_initializer import PositionInitializer
from ..solver.block_laplacian import BlockLaplacianSolver
from ..solver.direction_residual_function import DirectionResidualFunction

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
L1 reweighting is quadratic. BATA's code adds an absolute 1e-6 to the squared
residual instead; a relative constant keeps the smoothing independent of the
units, and is small against the spread of any usable scene.
"""


@dataclass(frozen=True)
class LinearPositionInitializer(PositionInitializer):
    """
    Positions keeping each difference close to its direction's line, by reweighted linear solves.

    Minimizes ``Σ w |(I − v v^T)(x_b − x_a)|`` subject to the mean projected
    distance ``Σ w v · (x_b − x_a) / Σ w`` being 1: the ShapeFit objective
    (Goldstein et al., 2016), BATA's "revised LUD" convex initialization. Each
    reweighting solves the least-squares form, one linear system with the
    Laplacian of the blocks ``u (I − v v^T)`` for the current reweighting u and
    the constraint, with the measurement weights w, as its right-hand side,
    scaled; the points, if any, are eliminated as in every solver step. The
    constraint stays fixed, so the reweightings minimize one objective. The
    first solve is exact for exact measurements; the reweightings by the L1
    norm keep outlier directions from dragging the start. The scales are those
    that best fit the positions.

    Parameters
    ----------
    iterations : int, default 10
        L1 reweightings after the first least-squares solve. BATA's code
        (``numofiterinit`` in ``demo.m``) runs 10 reweightings of its revised
        LUD, which fits the differences to scaled directions, re-fitting the
        scales each time, under the same mean-projection constraint.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the reduced systems.

    Raises
    ------
    ValueError
        If the number of reweightings is negative.
    """

    iterations: int = 10
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.iterations < 0:
            raise ValueError(
                f"Invalid iterations: must not be negative, got {self.iterations}."
            )

    @override
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidualFunction,
        scale_lower_bound: float,
    ) -> tuple[Float64Array, Float64Array]:
        directions = graph.directions
        laplacian_solver = BlockLaplacianSolver.from_graph(graph, self.linear_solver)
        is_fixed = graph.fixed_nodes()
        projectors = (
            np.eye(3) - directions[:, :, np.newaxis] * directions[:, np.newaxis, :]
        )
        weights = graph.weights
        positions = np.zeros((graph.node_count, 3))
        for _ in range(self.iterations + 1):
            positions = self._solve(
                graph, laplacian_solver, projectors, weights, is_fixed
            )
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
        laplacian_solver: BlockLaplacianSolver,
        projectors: Float64Array,
        weights: Float64Array,
        is_fixed: BoolArray,
    ) -> Float64Array:
        # The minimizer of Σ u |P (x_b − x_a)|² at Σ w v · (x_b − x_a) = Σ w: the
        # Laplacian solve with the constraint's gradient as right-hand side, scaled.
        node_weights = np.bincount(
            graph.sources, weights, graph.node_count
        ) + np.bincount(graph.targets, weights, graph.node_count)
        sides = graph.scatter(graph.weights[:, np.newaxis] * graph.directions)
        positions = laplacian_solver.solve(
            weights[:, np.newaxis, np.newaxis] * projectors,
            REGULARIZATION * node_weights,
            sides,
            is_fixed,
        ).values
        differences = positions[graph.targets] - positions[graph.sources]
        depth = float(
            np.sum(graph.weights * LinearAlgebra.dot(graph.directions, differences))
        )
        if depth > 0.0 and np.isfinite(depth):
            positions *= float(np.sum(graph.weights)) / depth
        return positions
