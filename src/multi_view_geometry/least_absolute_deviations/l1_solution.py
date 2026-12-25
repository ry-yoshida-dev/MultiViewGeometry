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
    """

    values: Float64Array
    iterations: int
    is_converged: bool
