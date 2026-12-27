from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class TangentRefinementResult:
    """
    Rotations after tangent-space refinement, with the steps each stage took.

    Parameters
    ----------
    rotations : Float64Array
        Refined absolute rotations with shape (N, 3, 3).
    l1_iterations : int
        Linearizations of the L1 stage.
    l1_solver_iterations : int
        Iterations of the L1 solver, summed over the linearizations.
    l1_costs : Float64Array
        L1 cost ``Σ |w φ|`` over all entries of the residuals before each
        linearization of the L1 stage and after the last, (l1_iterations + 1,),
        empty if the stage did not run.
    irls_iterations : int
        Steps of the reweighted stage.
    is_converged : bool
        Whether the last stage that ran stopped by its step tolerance rather than
        its iteration limit.
    """

    rotations: Float64Array
    l1_iterations: int
    l1_solver_iterations: int
    l1_costs: Float64Array
    irls_iterations: int
    is_converged: bool
