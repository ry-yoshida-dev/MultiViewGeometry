from __future__ import annotations

from enum import Enum

from .linear_system_solver import LinearSystemSolver
from .linear_system_solvers import (
    AutomaticLinearSystemSolver,
    ConjugateGradientLinearSystemSolver,
    DenseCholeskyLinearSystemSolver,
    SparseLULinearSystemSolver,
)


class LinearSystemMethod(Enum):
    """
    How sparse symmetric positive definite systems are solved.

    Attributes
    ----------
    AUTOMATIC : LinearSystemMethod
        The dense Cholesky factorization for small systems and for systems whose
        sparse factors would fill in, otherwise sparse LU; decided once per
        sparsity pattern. The default.
    DENSE_CHOLESKY : LinearSystemMethod
        LAPACK's Cholesky factorization of the dense matrix: cubic time and
        quadratic memory, unbeaten below a few thousand unknowns.
    SPARSE_LU : LinearSystemMethod
        SuperLU in symmetric mode with a minimum degree ordering computed once:
        fast while the factors stay sparse, as on sequences.
    CONJUGATE_GRADIENT : LinearSystemMethod
        Block-Jacobi preconditioned conjugate gradients, inexact inside Newton
        steps: linear memory, fast on well-connected graphs, slow on long chains.
    """

    AUTOMATIC = "automatic"
    DENSE_CHOLESKY = "dense_cholesky"
    SPARSE_LU = "sparse_lu"
    CONJUGATE_GRADIENT = "conjugate_gradient"

    def build(self) -> LinearSystemSolver:
        """Return the solver of this method with its default settings."""
        match self:
            case LinearSystemMethod.AUTOMATIC:
                return AutomaticLinearSystemSolver()
            case LinearSystemMethod.DENSE_CHOLESKY:
                return DenseCholeskyLinearSystemSolver()
            case LinearSystemMethod.SPARSE_LU:
                return SparseLULinearSystemSolver()
            case LinearSystemMethod.CONJUGATE_GRADIENT:
                return ConjugateGradientLinearSystemSolver()
