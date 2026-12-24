from enum import Enum

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from array_type import Float64Array
from scipy.linalg.lapack import dpotrf, dpotrs

DENSE_SIZE_LIMIT = 2000
"""
Largest system the direct solver factorizes as a dense matrix.

At this size a dense Cholesky factorization takes about 20 ms, which sparse LU
beats only on graphs with local connectivity; on well-connected graphs sparse
factors fill in and become several times slower.
"""

CONJUGATE_GRADIENT_TOLERANCE = 1e-10
"""Relative residual norm at which the conjugate gradient solver stops."""


class LinearSolver(Enum):
    """
    How a sparse symmetric positive definite system ``A x = b`` is solved.

    The averaging and positioning solvers reduce each step to such a system: a
    graph Laplacian over the cameras, or the reduced camera system left after
    eliminating the points.

    Attributes
    ----------
    DIRECT : LinearSolver
        A Cholesky factorization of the dense matrix up to ``DENSE_SIZE_LIMIT``
        unknowns, and sparse LU with a minimum degree ordering beyond. Exact to
        rounding. Sparse factors stay sparse on view graphs with local
        connectivity, such as sequences, but fill in on graphs where every camera
        sees cameras all over the scene, which then cost time and memory close to
        the dense matrix. The default.
    CONJUGATE_GRADIENT : LinearSolver
        Conjugate gradients with a Jacobi preconditioner, to a relative residual
        of ``CONJUGATE_GRADIENT_TOLERANCE``. Memory linear in the nonzeros, and
        fast on well-connected graphs, whose Laplacians are well conditioned; slow
        on long chains of cameras, whose condition numbers grow with the square of
        their length.
    """

    DIRECT = "direct"
    CONJUGATE_GRADIENT = "conjugate_gradient"

    @property
    def is_exact(self) -> bool:
        """
        Whether a solve is exact to rounding rather than to a tolerance.

        Returns
        -------
        bool
            ``True`` only for the direct solver.
        """
        match self:
            case LinearSolver.DIRECT:
                return True
            case LinearSolver.CONJUGATE_GRADIENT:
                return False

    def solve(
        self, matrix: sparse.csr_array, right_hand_sides: Float64Array
    ) -> Float64Array:
        """
        Solve ``A X = B`` for a symmetric positive definite matrix.

        Parameters
        ----------
        matrix : scipy.sparse.csr_array
            Symmetric positive definite matrix A with shape (M, M).
        right_hand_sides : Float64Array
            Right-hand sides B with shape (M, R).

        Returns
        -------
        Float64Array
            Solutions X with shape (M, R). A matrix that is only semidefinite
            gets a least-squares solution by the dense path.
        """
        size = matrix.shape[0]
        if size == 0:
            return np.zeros_like(right_hand_sides)
        match self:
            case LinearSolver.DIRECT:
                if size <= DENSE_SIZE_LIMIT:
                    return LinearSolver._dense_solve(matrix.toarray(), right_hand_sides)
                factor = sparse_linalg.splu(
                    sparse.csc_array(matrix), permc_spec="MMD_AT_PLUS_A"
                )
                return np.asarray(factor.solve(right_hand_sides), dtype=np.float64)
            case LinearSolver.CONJUGATE_GRADIENT:
                diagonal = matrix.diagonal()
                inverse = np.where(diagonal > 0.0, 1.0 / diagonal, 1.0)
                preconditioner = sparse.diags_array(inverse)
                solutions = np.empty_like(right_hand_sides)
                column_count = len(right_hand_sides.T)
                for column in range(column_count):
                    solution, _ = sparse_linalg.cg(
                        matrix,
                        right_hand_sides[:, column],
                        rtol=CONJUGATE_GRADIENT_TOLERANCE,
                        maxiter=10 * size,
                        M=preconditioner,
                    )
                    solutions[:, column] = solution
                return solutions

    @staticmethod
    def _dense_solve(
        matrix: Float64Array, right_hand_sides: Float64Array
    ) -> Float64Array:
        factor, info = dpotrf(matrix, lower=False, clean=False, overwrite_a=False)
        if info == 0:
            solutions, _ = dpotrs(factor, right_hand_sides, lower=False)
            return np.asarray(solutions, dtype=np.float64)
        least_squares = np.linalg.lstsq(matrix, right_hand_sides, rcond=None)
        return np.asarray(least_squares[0], dtype=np.float64)
