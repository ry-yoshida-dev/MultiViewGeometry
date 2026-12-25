from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .l1_problem import L1Problem
from .l1_solution import L1Solution


class L1Solver(ABC):
    """Iterative solver of least absolute deviations problems."""

    @abstractmethod
    def solve(
        self,
        problem: L1Problem,
        targets: Float64Array,
        round_index: int = 0,
        previous: L1Solution | None = None,
    ) -> L1Solution:
        """
        Minimize ``Σ |A X − B|`` over all entries, starting from ``X = 0``.

        Parameters
        ----------
        problem : L1Problem
            The matrix A and its normal-system solver.
        targets : Float64Array
            Targets B with shape (M, R).
        round_index : int, default 0
            Number of problems with the same matrix solved before this one in a
            sequence of linearizations; a solver may allow later rounds more
            iterations.
        previous : L1Solution | None, default None
            Solution of the previous problem of the sequence, whose state a
            solver may start from.

        Returns
        -------
        L1Solution
            The minimizer X with shape (N, R).
        """
