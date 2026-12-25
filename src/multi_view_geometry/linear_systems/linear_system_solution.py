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
    is_singular : bool, default False
        Whether the matrix turned out not to be positive definite and the
        solutions are the minimum-norm least-squares ones, which only the dense
        Cholesky solver returns; the others assume definiteness.
    """

    values: Float64Array
    is_converged: bool
    iterations: int
    is_singular: bool = False
