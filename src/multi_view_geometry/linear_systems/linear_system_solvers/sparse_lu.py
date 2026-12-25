from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from array_type import Float64Array, IntegerArray

from ..linear_system_solution import LinearSystemSolution
from ..linear_system_solver import LinearSystemSolver


@dataclass(frozen=True)
class SparseLULinearSystemSolver(LinearSystemSolver):
    """
    Sparse LU factorization by SuperLU in its symmetric mode.

    The matrix is positive definite, so no pivoting is needed: the diagonal
    pivot threshold is 0 and SuperLU's symmetric mode keeps the fill-reducing
    order, a minimum degree ordering of the pattern, which :meth:`prepared`
    computes once per pattern. Exact to rounding. Factors stay sparse on view
    graphs with local connectivity, such as sequences, but fill in on graphs
    where every camera sees cameras all over the scene. SciPy has no sparse
    Cholesky factorization. Unlike the dense solver, it does not handle
    matrices that are only positive semidefinite: an exactly zero pivot raises
    ``RuntimeError``, and a pivot that rounding leaves slightly off zero gives
    an inaccurate solution without warning, so callers fix the gauge or
    regularize first, as rotation averaging and global positioning do.

    Parameters
    ----------
    ordering : IntegerArray or None, default None
        Symmetric permutation of the unknowns applied before the factorization;
        None computes a minimum degree ordering for every matrix.
    """

    ordering: IntegerArray | None = None

    @override
    def prepared(
        self, pattern: sparse.csr_array, block_size: int
    ) -> LinearSystemSolver:
        del block_size
        size = pattern.shape[0]
        if size == 0:
            return self
        # A diagonally dominant matrix of the same pattern, whose factorization
        # in symmetric mode yields the minimum degree ordering of the pattern.
        magnitudes = sparse.csr_array(
            (np.ones(pattern.nnz), pattern.indices, pattern.indptr), shape=pattern.shape
        )
        row_counts = np.diff(pattern.indptr).astype(np.float64)
        dominant = magnitudes + sparse.diags_array(row_counts + 1.0)
        factor = sparse_linalg.splu(
            sparse.csc_array(dominant),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        return SparseLULinearSystemSolver(
            ordering=np.asarray(factor.perm_c, dtype=np.int64)
        )

    @override
    def solve(
        self,
        matrix: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
        return self.factorized(matrix)(right_hand_sides)

    @override
    def factorized(
        self, matrix: sparse.csr_array
    ) -> Callable[[Float64Array], LinearSystemSolution]:
        if matrix.shape[0] == 0:
            return lambda right_hand_sides: LinearSystemSolution(
                np.zeros_like(right_hand_sides), True, 0
            )
        if self.ordering is None:
            factor = sparse_linalg.splu(
                sparse.csc_array(matrix),
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
            return lambda right_hand_sides: LinearSystemSolution(
                np.asarray(factor.solve(right_hand_sides), dtype=np.float64), True, 0
            )
        order = self.ordering
        permuted_factor = sparse_linalg.splu(
            sparse.csc_array(matrix[order][:, order]),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )

        def solve_permuted(right_hand_sides: Float64Array) -> LinearSystemSolution:
            solutions = np.empty_like(right_hand_sides)
            solutions[order] = permuted_factor.solve(
                np.ascontiguousarray(right_hand_sides[order])
            )
            return LinearSystemSolution(solutions, True, 0)

        return solve_permuted
