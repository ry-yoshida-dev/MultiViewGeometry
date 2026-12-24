from enum import Enum

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from array_type import Float64Array
from scipy.linalg.lapack import dpotrf, dpotrs
from scipy.sparse import csgraph

ALWAYS_DENSE_SIZE = 1000
"""
Largest system the direct solver always factorizes as a dense matrix.

A dense Cholesky factorization of this size takes a few milliseconds, too little
for the choice of a sparse factorization to pay off.
"""

DENSE_SIZE_LIMIT = 12000
"""
Largest system the direct solver may factorize as a dense matrix.

Its dense matrix takes 1.2 GB and its factorization about 3 s; beyond it the
sparse factorization is used whatever its fill-in, or the conjugate gradient
solver should be chosen.
"""

DENSE_ENVELOPE_FRACTION = 0.05
"""
Envelope fraction above which the direct solver prefers the dense factorization.

The envelope of the matrix in reverse Cuthill-McKee order, as a fraction of its
lower triangle, bounds the fill-in of its Cholesky factor. Measured on Laplacians
of 3x3 blocks with 6000 to 12000 unknowns: graphs where cameras see neighbors
only have fractions below 0.01, and sparse LU solves them in milliseconds; random
graphs of degree 12 have fractions near 0.25, and sparse LU takes 1 to 8 times as
long as the dense Cholesky factorization.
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
        Sparse LU with a minimum degree ordering when the factors stay sparse, as
        on view graphs with local connectivity such as sequences, and a dense
        Cholesky factorization when they would fill in, as on graphs where every
        camera sees cameras all over the scene, up to ``DENSE_SIZE_LIMIT``
        unknowns. The fill-in is predicted by the envelope of the matrix in
        reverse Cuthill-McKee order. Exact to rounding. The default.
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
                if size <= ALWAYS_DENSE_SIZE or (
                    size <= DENSE_SIZE_LIMIT
                    and LinearSolver.envelope_fraction(matrix) > DENSE_ENVELOPE_FRACTION
                ):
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
    def envelope_fraction(matrix: sparse.csr_array) -> float:
        """
        Envelope of a symmetric matrix in reverse Cuthill-McKee order.

        Parameters
        ----------
        matrix : scipy.sparse.csr_array
            Symmetric matrix with shape (M, M) and a nonzero diagonal.

        Returns
        -------
        float
            Entries between the first nonzero of each row and the diagonal,
            summed over the rows, over ``M (M - 1) / 2``; 0 for ``M < 2``.
        """
        size = matrix.shape[0]
        if size < 2:
            return 0.0
        order = csgraph.reverse_cuthill_mckee(matrix, symmetric_mode=True)
        position = np.empty(size, dtype=np.int64)
        position[order] = np.arange(size)
        rows = np.repeat(np.arange(size), np.diff(matrix.indptr))
        first = np.arange(size)
        np.minimum.at(first, position[rows], position[matrix.indices])
        return float(np.sum(np.arange(size) - first)) / (size * (size - 1) / 2)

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
