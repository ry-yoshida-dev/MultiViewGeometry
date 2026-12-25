from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array
from scipy.linalg.lapack import dpotrf, dpotrs

from ..linear_system_solution import LinearSystemSolution
from ..linear_system_solver import LinearSystemSolver


@dataclass(frozen=True)
class DenseCholeskyLinearSystemSolver(LinearSystemSolver):
    """
    Cholesky factorization of the dense matrix by LAPACK.

    Exact to rounding, with time cubic and memory quadratic in the size, which
    beats sparse factorizations on small systems and on systems whose sparse
    factors fill in. A matrix that is only positive semidefinite gets the
    minimum-norm least-squares solution instead, marked ``is_singular`` so that
    the caller can tell.
    """

    @override
    def solve(
        self,
        matrix: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
        if matrix.shape[0] == 0:
            return LinearSystemSolution(np.zeros_like(right_hand_sides), True, 0)
        dense = matrix.toarray()
        factor, info = dpotrf(dense, lower=False, clean=False, overwrite_a=False)
        if info == 0:
            solutions, _ = dpotrs(factor, right_hand_sides, lower=False)
            return LinearSystemSolution(
                np.asarray(solutions, dtype=np.float64), True, 0
            )
        least_squares = np.linalg.lstsq(dense, right_hand_sides, rcond=None)
        return LinearSystemSolution(
            np.asarray(least_squares[0], dtype=np.float64), True, 0, is_singular=True
        )

    @override
    def factorized(
        self, matrix: sparse.csr_array
    ) -> Callable[[Float64Array], LinearSystemSolution]:
        if matrix.shape[0] == 0:
            return lambda right_hand_sides: LinearSystemSolution(
                np.zeros_like(right_hand_sides), True, 0
            )
        dense = matrix.toarray()
        factor, info = dpotrf(dense, lower=False, clean=False, overwrite_a=False)
        if info == 0:

            def solve_factorized(
                right_hand_sides: Float64Array,
            ) -> LinearSystemSolution:
                solutions, _ = dpotrs(factor, right_hand_sides, lower=False)
                return LinearSystemSolution(
                    np.asarray(solutions, dtype=np.float64), True, 0
                )

            return solve_factorized
        inverse = np.asarray(np.linalg.pinv(dense, hermitian=True), dtype=np.float64)
        return lambda right_hand_sides: LinearSystemSolution(
            inverse @ right_hand_sides, True, 0, is_singular=True
        )
