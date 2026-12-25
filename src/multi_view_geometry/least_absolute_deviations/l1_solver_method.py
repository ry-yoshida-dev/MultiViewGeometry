from __future__ import annotations

from enum import Enum

from .l1_solver import L1Solver
from .l1_solvers import AdmmL1Solver, IrlsL1Solver


class L1SolverMethod(Enum):
    """
    Choice of a least absolute deviations solver.

    Attributes
    ----------
    ADMM : L1SolverMethod
        :class:`AdmmL1Solver`: GLOMAP's solver; one factorization for a whole
        sequence of problems, then cheap iterations whose count GLOMAP limits.
    IRLS : L1SolverMethod
        :class:`IrlsL1Solver`: reweighted least squares to a tolerance; one
        factorization per column and iteration.
    """

    ADMM = "admm"
    IRLS = "irls"

    def build(self) -> L1Solver:
        """Create the solver of this method with its default settings."""
        match self:
            case L1SolverMethod.ADMM:
                return AdmmL1Solver()
            case L1SolverMethod.IRLS:
                return IrlsL1Solver()
