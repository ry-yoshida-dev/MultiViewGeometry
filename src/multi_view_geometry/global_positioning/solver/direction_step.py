from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class DirectionStep:
    """
    One damped Gauss-Newton step of :class:`DirectionSolver`, projected onto the scale bound.

    Parameters
    ----------
    positions : Float64Array
        Step of every node's position, (node_count, 3).
    scales : Float64Array
        Step of every scale, (E,), clipped so that no scale falls below the
        bound.
    predicted_decrease : float
        Decrease of the cost that the reweighted linear model predicts for the
        clipped step.
    gradient_norm : float
        Largest entry of the projected gradient of the cost at the point of the
        step, over the free positions and scales.
    is_solved : bool
        Whether the linear solve met its tolerance.
    """

    positions: Float64Array
    scales: Float64Array
    predicted_decrease: float
    gradient_norm: float
    is_solved: bool
