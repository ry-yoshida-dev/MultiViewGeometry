from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array


@dataclass(frozen=True, eq=False)
class DirectionSolution:
    """
    Positions and scales found by :class:`DirectionSolver`.

    Parameters
    ----------
    positions : Float64Array
        Positions of all nodes, (node_count, 3); NaN for nodes without
        measurements.
    scales : Float64Array
        Scale of each measurement, (E,).
    is_used : BoolArray
        Whether each measurement stayed in the solve, (E,).
    cost : float
        Final cost ``Σ w ρ(|r|²) / 2``.
    iterations : int
        Steps taken, accepted or not.
    is_converged : bool
        Whether a tolerance or a vanishing trust region stopped the solver,
        rather than the iteration limit or an inexact linear solve.
    """

    positions: Float64Array
    scales: Float64Array
    is_used: BoolArray
    cost: float
    iterations: int
    is_converged: bool
