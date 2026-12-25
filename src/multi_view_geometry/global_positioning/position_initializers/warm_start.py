from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..direction_graph import DirectionGraph
from ..position_initializer import PositionInitializer
from ..solver.direction_residual_function import DirectionResidualFunction


@dataclass(frozen=True, eq=False)
class WarmStartPositionInitializer(PositionInitializer):
    """
    Given camera centers, such as an earlier solution or position priors.

    The eliminated nodes, the points, start where their rays from the given
    centers meet in the least-squares sense, and the scales are those that
    best fit the positions. Cameras without a finite center, and points whose
    rays are parallel, start at the centroid of the given centers.

    Parameters
    ----------
    centers : Float64Array
        Center of each camera, (N, 3), in any similarity frame.

    Raises
    ------
    ValueError
        If the centers do not have shape (N, 3) or none is finite.
    """

    centers: Float64Array

    def __post_init__(self) -> None:
        """Validate the centers."""
        if self.centers.ndim != 2 or self.centers.shape[1:] != (3,):
            raise ValueError(
                f"Invalid centers: must have shape (N, 3), got shape {self.centers.shape}."
            )
        if not np.any(np.all(np.isfinite(self.centers), axis=1)):
            raise ValueError("Invalid centers: at least one must be finite.")

    @override
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidualFunction,
        scale_lower_bound: float,
    ) -> tuple[Float64Array, Float64Array]:
        kept_count = graph.kept_count
        if len(self.centers) != kept_count:
            raise ValueError(
                f"Invalid centers: must have {kept_count} rows to match the cameras, got {len(self.centers)}."
            )
        is_finite = np.all(np.isfinite(self.centers), axis=1)
        centroid = np.mean(self.centers[is_finite], axis=0)
        positions = np.tile(centroid, (graph.node_count, 1))
        positions[:kept_count][is_finite] = self.centers[is_finite]
        is_eliminated = graph.is_eliminated
        if np.any(is_eliminated):
            # Each point minimizes Σ |(I − v v^T)(x − c)|² over its rays.
            directions = graph.directions[is_eliminated]
            projectors = (
                np.eye(3) - directions[:, :, np.newaxis] * directions[:, np.newaxis, :]
            )
            local = graph.targets[is_eliminated] - kept_count
            point_count = graph.node_count - kept_count
            scatter = sparse.csr_array(
                (np.ones(len(local)), (local, np.arange(len(local)))),
                shape=(point_count, len(local)),
            )
            matrices = np.asarray(
                scatter @ projectors.reshape(-1, 9), dtype=np.float64
            ).reshape(point_count, 3, 3)
            sides = np.asarray(
                scatter
                @ LinearAlgebra.einsum(
                    "eij,ej->ei", projectors, positions[graph.sources[is_eliminated]]
                ),
                dtype=np.float64,
            )
            solved, determinants = LinearAlgebra.symmetric_solve(matrices, sides)
            is_regular = np.abs(determinants) > 1e-12
            positions[kept_count:][is_regular] = solved[is_regular]
        differences = positions[graph.targets] - positions[graph.sources]
        scales = residual.optimal_scales(
            graph.directions, differences, scale_lower_bound
        )
        return (positions, scales)
