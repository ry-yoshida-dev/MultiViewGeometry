from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable

import scipy.sparse as sparse
from array_type import Float64Array

from .linear_system_solution import LinearSystemSolution


class LinearSystemSolver(ABC):
    """
    Solver of sparse symmetric positive definite systems ``A X = B``.

    The averaging and positioning solvers reduce each step to such a system: a
    graph Laplacian over the cameras, or the camera system left after the points
    are eliminated. Its sparsity stays the same over the steps of one problem,
    so the analysis of the pattern is done once by :meth:`prepared`, and
    iterations that solve with one matrix many times, such as ADMM, factorize it
    once by :meth:`factorized`.
    """

    def prepared(
        self, pattern: sparse.csr_array, block_size: int
    ) -> LinearSystemSolver:
        """
        Return this solver specialized to systems with the sparsity of ``pattern``.

        Parameters
        ----------
        pattern : scipy.sparse.csr_array
            Matrix with the sparsity of every later system, (M, M); its values
            are ignored.
        block_size : int
            Size of the blocks of unknowns that belong together, such as 3 for
            the coordinates of a point; M is a multiple of it.

        Returns
        -------
        LinearSystemSolver
            The solver to use for the systems of this pattern; this solver when
            it analyses nothing.
        """
        del pattern, block_size
        return self

    @abstractmethod
    def solve(
        self,
        matrix: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
        """
        Solve ``A X = B`` for a symmetric positive definite matrix.

        Parameters
        ----------
        matrix : scipy.sparse.csr_array
            Symmetric positive definite matrix A with shape (M, M).
        right_hand_sides : Float64Array
            Right-hand sides B with shape (M, R).
        is_inexact : bool, default False
            Whether an approximate solution suffices, as for the step of a
            Newton-type method, which iterative solvers stop at a looser
            tolerance; direct solvers ignore it.

        Returns
        -------
        LinearSystemSolution
            The solutions and whether they converged.
        """

    def factorized(
        self, matrix: sparse.csr_array
    ) -> Callable[[Float64Array], LinearSystemSolution]:
        """
        Return a function that solves ``A X = B`` for right-hand sides given later.

        Direct solvers factorize the matrix once here; the default solves anew
        for each call.

        Parameters
        ----------
        matrix : scipy.sparse.csr_array
            Symmetric positive definite matrix A with shape (M, M).

        Returns
        -------
        Callable[[Float64Array], LinearSystemSolution]
            Function of right-hand sides with shape (M, R).
        """
        return functools.partial(self.solve, matrix)
