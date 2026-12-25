from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class LinearSystemSolution:
    """
    Solutions of ``A X = B`` and whether they reached the requested accuracy.

    Attributes
    ----------
    values : Float64Array
        Solutions X with shape (M, R).
    is_converged : bool
        Whether every column reached the solver's tolerance; always for direct
        solvers.
    iterations : int
        Iterations of an iterative solver, summed over the columns; 0 for direct
        solvers.
    """

    values: Float64Array
    is_converged: bool
    iterations: int
