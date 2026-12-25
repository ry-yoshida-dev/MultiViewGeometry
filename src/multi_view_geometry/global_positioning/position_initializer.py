from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .direction_graph import DirectionGraph
from .solver.direction_residual_function import DirectionResidualFunction


class PositionInitializer(ABC):
    """Start of the positions and scales that the direction solver refines."""

    @abstractmethod
    def initialize(
        self,
        graph: DirectionGraph,
        residual: DirectionResidualFunction,
        scale_lower_bound: float,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Return starting positions and scales.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        residual : DirectionResidualFunction
            Form of the residuals the solver minimizes.
        scale_lower_bound : float
            Smallest scale.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Positions of all nodes, (node_count, 3), and scales of all
            measurements, (E,), at least the lower bound.
        """
