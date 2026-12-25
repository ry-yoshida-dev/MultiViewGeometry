from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array

from ..l1_problem import L1Problem
from ..l1_solution import L1Solution
from ..l1_solver import L1Solver


@dataclass(frozen=True)
class IrlsL1Solver(L1Solver):
    """
    Iteratively reweighted least squares for least absolute deviations.

    Each iteration weights every residual entry by ``1 / max(|r|, ε)`` and solves
    the weighted normal equations of each column, a majorize-minimize step of
    the smoothed objective, so the cost never increases. It stops when no entry
    of the solution moves by more than the tolerance. Every iteration factorizes
    one matrix per column, where ADMM factorizes once, but it needs no penalty
    parameter and converges to the tolerance asked for.

    In rotation averaging it is impractical beyond a few hundred cameras and
    no more accurate: on 2000 cameras of degree 12 with 40% outliers it took 57
    to 73 s against ADMM's 2.3 to 3.8 s, reaching its iteration limit in every
    linearization, and left 44, 35, and 28 cameras off by more than 10 degrees
    on three seeds where ADMM left 36, 30, and 23.

    Parameters
    ----------
    smoothing : float, default 1e-6
        Residual magnitude ε below which a residual is weighted as if it were ε,
        in the units of the targets.
    tolerance : float, default 1e-6
        Largest change of a solution entry at which the iteration stops, in the
        units of the solution.
    max_iterations : int, default 100
        Iteration limit.

    Raises
    ------
    ValueError
        If the smoothing or the tolerance is not positive and finite, or the
        iteration limit is not positive.
    """

    smoothing: float = 1e-6
    tolerance: float = 1e-6
    max_iterations: int = 100

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("smoothing", self.smoothing),
            ("tolerance", self.tolerance),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if self.max_iterations < 1:
            raise ValueError(
                f"Invalid max_iterations: must be positive, got {self.max_iterations}."
            )

    @override
    def solve(
        self,
        problem: L1Problem,
        targets: Float64Array,
        round_index: int = 0,
        previous: L1Solution | None = None,
    ) -> L1Solution:
        del round_index, previous
        matrix = problem.matrix
        rows, columns = matrix.shape
        values = np.zeros((columns, len(targets.T)))
        if rows == 0 or columns == 0:
            return L1Solution(values, 0, True)
        transpose = sparse.csr_array(matrix.T)
        iterations = 0
        for _ in range(self.max_iterations):
            iterations += 1
            residuals = np.asarray(matrix @ values, dtype=np.float64) - targets
            weights = 1.0 / np.maximum(np.abs(residuals), self.smoothing)
            updated = np.empty_like(values)
            for column in range(len(targets.T)):
                column_weights = weights[:, column]
                normal = sparse.csr_array(
                    transpose @ sparse.diags_array(column_weights) @ matrix
                )
                right_hand_side = transpose @ (column_weights * targets[:, column])
                updated[:, column] = problem.solver.solve(
                    normal, np.asarray(right_hand_side, dtype=np.float64)[:, np.newaxis]
                ).values[:, 0]
            change = float(np.linalg.norm((updated - values).ravel(), np.inf))
            values = updated
            if change < self.tolerance:
                return L1Solution(values, iterations, True)
        return L1Solution(values, iterations, False)
