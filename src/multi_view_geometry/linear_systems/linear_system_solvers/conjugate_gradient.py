from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from array_type import Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra
from ..linear_system_solution import LinearSystemSolution
from ..linear_system_solver import LinearSystemSolver


@dataclass(frozen=True)
class ConjugateGradientLinearSystemSolver(LinearSystemSolver):
    """
    Conjugate gradients with a block-Jacobi preconditioner.

    The preconditioner inverts the diagonal blocks of the size given to
    :meth:`prepared`, the 3x3 blocks of a camera or point, or the diagonal when
    unprepared. Memory linear in the nonzeros, and fast on well-connected graphs,
    whose Laplacians are well conditioned; slow on long chains of cameras, whose
    condition numbers grow with the square of their length. A column that does
    not reach its tolerance within the iteration limit is reported through
    ``LinearSystemSolution.is_converged``.

    Parameters
    ----------
    tolerance : float, default 1e-10
        Relative residual norm of an exact solve.
    forcing_tolerance : float, default 0.1
        Relative residual norm of an inexact solve, the forcing term of an
        inexact Newton step (the default of BundleAdjustment's iterative Schur
        solver and of Ceres).
    max_iteration_factor : int, default 10
        Iteration limit per column as a multiple of the size.
    block_size : int, default 1
        Size of the diagonal blocks of the preconditioner.

    Raises
    ------
    ValueError
        If a tolerance is not in (0, 1) or a size or factor not positive.
    """

    tolerance: float = 1e-10
    forcing_tolerance: float = 0.1
    max_iteration_factor: int = 10
    block_size: int = 1

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("tolerance", self.tolerance),
            ("forcing tolerance", self.forcing_tolerance),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"Invalid {name}: must lie in (0, 1), got {value}.")
        for name, count in (
            ("max iteration factor", self.max_iteration_factor),
            ("block size", self.block_size),
        ):
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")

    @override
    def prepared(
        self, pattern: sparse.csr_array, block_size: int
    ) -> LinearSystemSolver:
        del pattern
        return ConjugateGradientLinearSystemSolver(
            tolerance=self.tolerance,
            forcing_tolerance=self.forcing_tolerance,
            max_iteration_factor=self.max_iteration_factor,
            block_size=block_size,
        )

    @override
    def solve(
        self,
        matrix: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
        if matrix.shape[0] == 0:
            return LinearSystemSolution(np.zeros_like(right_hand_sides), True, 0)
        return self._solve(
            matrix, self.preconditioner(matrix), right_hand_sides, is_inexact
        )

    @override
    def factorized(
        self, matrix: sparse.csr_array
    ) -> Callable[[Float64Array], LinearSystemSolution]:
        if matrix.shape[0] == 0:
            return lambda right_hand_sides: LinearSystemSolution(
                np.zeros_like(right_hand_sides), True, 0
            )
        preconditioner = self.preconditioner(matrix)
        return lambda right_hand_sides: self._solve(
            matrix, preconditioner, right_hand_sides, False
        )

    def _solve(
        self,
        matrix: sparse.csr_array,
        preconditioner: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool,
    ) -> LinearSystemSolution:
        size = matrix.shape[0]
        tolerance = self.forcing_tolerance if is_inexact else self.tolerance
        solutions = np.zeros_like(right_hand_sides)
        is_converged = True
        iterations = [0]

        def count(_: Float64Array) -> None:
            iterations[0] += 1

        for column in range(len(right_hand_sides.T)):
            solution, info = sparse_linalg.cg(
                matrix,
                right_hand_sides[:, column],
                rtol=tolerance,
                maxiter=self.max_iteration_factor * size,
                M=preconditioner,
                callback=count,
            )
            solutions[:, column] = solution
            is_converged = is_converged and info == 0
        return LinearSystemSolution(solutions, is_converged, iterations[0])

    def preconditioner(self, matrix: sparse.csr_array) -> sparse.csr_array:
        """
        Return the inverse of the block diagonal of ``matrix``.

        Blocks that are singular fall back to the inverse of their diagonal, and
        zero diagonal entries to 1.

        Parameters
        ----------
        matrix : scipy.sparse.csr_array
            Symmetric matrix whose size is a multiple of the block size.
        """
        size = matrix.shape[0]
        block = self.block_size if size % self.block_size == 0 else 1
        count = size // block
        blocked = sparse.bsr_array(matrix, blocksize=(block, block))
        pointers: IntegerArray = np.asarray(blocked.indptr, dtype=np.int64)
        block_rows = np.repeat(np.arange(count), pointers[1:] - pointers[:-1])
        is_diagonal = np.equal(np.asarray(blocked.indices, dtype=np.int64), block_rows)
        blocks = np.zeros((count, block, block))
        blocks[block_rows[is_diagonal]] = np.asarray(blocked.data, dtype=np.float64)[
            is_diagonal
        ]
        diagonals = np.diagonal(blocks, axis1=1, axis2=2)
        scales = np.where(diagonals > 0.0, diagonals, 1.0)
        normalized = blocks / np.sqrt(
            scales[:, :, np.newaxis] * scales[:, np.newaxis, :]
        )
        if block == 3:
            inverses, determinants = LinearAlgebra.symmetric_inverses(normalized)
        else:
            determinants = LinearAlgebra.determinants(normalized)
            inverses = np.zeros_like(blocks)
            is_invertible = np.greater(np.abs(determinants), 1e-12)
            inverses[is_invertible] = np.linalg.inv(normalized[is_invertible])
        is_regular = np.greater(np.abs(determinants), 1e-12)
        inverses[~is_regular] = np.eye(block)
        inverses /= np.sqrt(scales[:, :, np.newaxis] * scales[:, np.newaxis, :])
        return sparse.csr_array(
            sparse.bsr_array(
                (inverses, np.arange(count), np.arange(count + 1)),
                shape=(size, size),
            )
        )
