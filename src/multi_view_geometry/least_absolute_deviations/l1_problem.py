from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import scipy.sparse as sparse
from array_type import Float64Array

from ..linear_systems import LinearSystemSolution, LinearSystemSolver


@dataclass(frozen=True, eq=False)
class L1Problem:
    """
    Least absolute deviations ``min_X Σ |A X − B|`` with a fixed sparse matrix A.

    The sum runs over all entries, so every column of X is its own problem, and
    the problems of a sequence that share A, such as the linearizations of
    rotation averaging, share the analysis and factorization of ``A^T A``,
    computed once on first use.

    Parameters
    ----------
    matrix : scipy.sparse.csr_array
        Matrix A with shape (M, N) and full column rank.
    linear_solver : LinearSystemSolver
        Solver of the N x N normal systems.
    """

    matrix: sparse.csr_array
    linear_solver: LinearSystemSolver

    @property
    def variable_count(self) -> int:
        """Return the number of unknowns per column N."""
        return self.matrix.shape[1]

    @cached_property
    def normal_matrix(self) -> sparse.csr_array:
        """Return ``A^T A``, (N, N)."""
        return sparse.csr_array(self.matrix.T @ self.matrix)

    @cached_property
    def solver(self) -> LinearSystemSolver:
        """Return the linear solver prepared for the pattern of ``A^T A``."""
        return self.linear_solver.prepared(self.normal_matrix, 1)

    def solve_normal(self, right_hand_sides: Float64Array) -> LinearSystemSolution:
        """
        Solve ``A^T A X = C`` by a factorization computed once.

        Parameters
        ----------
        right_hand_sides : Float64Array
            Right-hand sides C with shape (N, R).
        """
        return self._normal_solve(right_hand_sides)

    @cached_property
    def _normal_solve(self) -> Callable[[Float64Array], LinearSystemSolution]:
        return self.solver.factorized(self.normal_matrix)
