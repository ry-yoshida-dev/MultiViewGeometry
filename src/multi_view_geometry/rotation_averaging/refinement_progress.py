from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class RefinementProgress:
    """
    Rotations after tangent-space refinement, with the steps each stage took.

    Parameters
    ----------
    rotations : Float64Array
        Refined absolute rotations with shape (N, 3, 3).
    l1_iterations : int
        Steps of the L1 stage.
    irls_iterations : int
        Steps of the robust stage.
    is_converged : bool
        Whether the last stage that ran stopped by its step tolerance rather than
        its iteration limit.
    """

    rotations: Float64Array
    l1_iterations: int
    irls_iterations: int
    is_converged: bool
