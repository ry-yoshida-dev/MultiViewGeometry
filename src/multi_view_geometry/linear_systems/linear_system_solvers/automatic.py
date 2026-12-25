from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array
from scipy.sparse import csgraph

from ..linear_system_solution import LinearSystemSolution
from ..linear_system_solver import LinearSystemSolver
from .dense_cholesky import DenseCholeskyLinearSystemSolver
from .sparse_lu import SparseLULinearSystemSolver


@dataclass(frozen=True)
class AutomaticLinearSystemSolver(LinearSystemSolver):
    """
    The dense Cholesky or the sparse LU factorization, whichever the pattern suits.

    Small systems are factorized densely. Larger ones are factorized sparsely
    when their factors stay sparse, as on view graphs with local connectivity,
    and densely, up to a size limit, when they would fill in, as on graphs where
    every camera sees cameras all over the scene. The fill-in is predicted by
    the envelope of the matrix in reverse Cuthill-McKee order, which bounds it.
    :meth:`prepared` decides once per pattern.

    Parameters
    ----------
    always_dense_size : int, default 1000
        Largest system always factorized densely: its dense factorization is
        too cheap for a sparse one to pay off.
    dense_size_limit : int, default 12000
        Largest system ever factorized densely: its dense matrix takes 1.2 GB and
        its factorization, cubic in the size, about (12000 / 1000)³ ≈ 1700 times
        the work of one at the always-dense size.
    dense_envelope_fraction : float, default 0.05
        Envelope fraction above which a system is factorized densely. Measured on
        Laplacians of 3x3 blocks with 6000 to 12000 unknowns: graphs where cameras
        see neighbors only have fractions below 0.01, and sparse LU solves them
        in a small fraction of the dense factorization's time; random graphs of degree 12 have fractions near 0.25, and
        sparse LU takes 1 to 8 times as long as the dense Cholesky factorization.
    dense : DenseCholeskyLinearSystemSolver, optional
        The dense solver.
    sparse_solver : SparseLULinearSystemSolver, optional
        The sparse solver.

    Raises
    ------
    ValueError
        If a size is negative, the sizes are not ordered, or the fraction is not
        in [0, 1].
    """

    always_dense_size: int = 1000
    dense_size_limit: int = 12000
    dense_envelope_fraction: float = 0.05
    dense: DenseCholeskyLinearSystemSolver = field(
        default_factory=DenseCholeskyLinearSystemSolver
    )
    sparse_solver: SparseLULinearSystemSolver = field(
        default_factory=SparseLULinearSystemSolver
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0 <= self.always_dense_size <= self.dense_size_limit:
            raise ValueError(
                f"Invalid dense sizes: must satisfy 0 <= {self.always_dense_size} <= {self.dense_size_limit}."
            )
        if not 0.0 <= self.dense_envelope_fraction <= 1.0:
            raise ValueError(
                f"Invalid dense envelope fraction: must lie in [0, 1], got {self.dense_envelope_fraction}."
            )

    def chosen(self, pattern: sparse.csr_array) -> LinearSystemSolver:
        """
        Return the solver chosen for systems with the sparsity of ``pattern``.

        Parameters
        ----------
        pattern : scipy.sparse.csr_array
            Symmetric matrix with a nonzero diagonal, (M, M).
        """
        size = pattern.shape[0]
        if size <= self.always_dense_size or (
            size <= self.dense_size_limit
            and self.envelope_fraction(pattern) > self.dense_envelope_fraction
        ):
            return self.dense
        return self.sparse_solver

    @override
    def prepared(
        self, pattern: sparse.csr_array, block_size: int
    ) -> LinearSystemSolver:
        return self.chosen(pattern).prepared(pattern, block_size)

    @override
    def solve(
        self,
        matrix: sparse.csr_array,
        right_hand_sides: Float64Array,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
        return self.chosen(matrix).solve(matrix, right_hand_sides, is_inexact)

    @override
    def factorized(
        self, matrix: sparse.csr_array
    ) -> Callable[[Float64Array], LinearSystemSolution]:
        return self.chosen(matrix).factorized(matrix)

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
