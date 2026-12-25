from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class L1Solution:
    """
    Solution of a least absolute deviations problem, with how it was reached.

    Parameters
    ----------
    values : Float64Array
        Solution X with shape (N, R).
    iterations : int
        Iterations of the solver.
    is_converged : bool
        Whether the solver met its tolerance before its iteration limit.
    duals : Float64Array | None, default None
        Scaled dual variables at the end, (M, R), from which a solver may start
        the next problem of a sequence with the same matrix; None if the solver
        has none.
    penalty : float | None, default None
        Penalty parameter at the end, to which the scaled dual variables refer;
        None if the solver has none.
    """

    values: Float64Array
    iterations: int
    is_converged: bool
    duals: Float64Array | None = None
    penalty: float | None = None
