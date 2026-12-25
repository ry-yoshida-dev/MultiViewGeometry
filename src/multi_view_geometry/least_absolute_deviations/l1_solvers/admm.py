from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..l1_problem import L1Problem
from ..l1_solution import L1Solution
from ..l1_solver import L1Solver


@dataclass(frozen=True)
class AdmmL1Solver(L1Solver):
    """
    Alternating direction method of multipliers for least absolute deviations.

    The splitting ``z = A X − B`` of Boyd et al. ("Distributed Optimization and
    Statistical Learning via the Alternating Direction Method of Multipliers",
    2011, section 6.1), as COLMAP's ``LeastAbsoluteDeviationSolver``
    implements it for GLOMAP's rotation averaging: each iteration solves the
    normal equations of A, factorized once for the whole sequence, shrinks the
    residuals, and updates the scaled dual variable. It stops when the primal
    and dual residual norms meet Boyd et al.'s absolute and relative
    tolerances. GLOMAP allows the first linearization 10 iterations and doubles
    the limit with each later one up to 100
    (glomap/estimators/global_rotation_averaging.cc, ``SolveL1Regression``);
    the other defaults are COLMAP's.

    Parameters
    ----------
    penalty : float, default 1.0
        Augmented Lagrangian parameter ρ. COLMAP's ``rho``.
    relaxation : float, default 1.0
        Over-relaxation parameter α, typically in [1, 1.8]. COLMAP's ``alpha``.
    absolute_tolerance : float, default 1e-4
        Absolute part of the stopping thresholds. COLMAP's
        ``absolute_tolerance``.
    relative_tolerance : float, default 1e-2
        Relative part of the stopping thresholds. COLMAP's
        ``relative_tolerance``.
    initial_iterations : int, default 10
        Iteration limit of the first round.
    max_iterations : int, default 100
        Iteration limit of any round, reached by doubling.

    Raises
    ------
    ValueError
        If the penalty is not positive, the relaxation not in (0, 2), a
        tolerance negative, or an iteration limit not positive or the limits
        not ordered.
    """

    penalty: float = 1.0
    relaxation: float = 1.0
    absolute_tolerance: float = 1e-4
    relative_tolerance: float = 1e-2
    initial_iterations: int = 10
    max_iterations: int = 100

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (math.isfinite(self.penalty) and self.penalty > 0.0):
            raise ValueError(
                f"Invalid penalty: must be positive and finite, got {self.penalty}."
            )
        if not 0.0 < self.relaxation < 2.0:
            raise ValueError(
                f"Invalid relaxation: must lie in (0, 2), got {self.relaxation}."
            )
        for name, value in (
            ("absolute tolerance", self.absolute_tolerance),
            ("relative tolerance", self.relative_tolerance),
        ):
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"Invalid {name}: must be finite and not negative, got {value}."
                )
        if not 1 <= self.initial_iterations <= self.max_iterations:
            raise ValueError(
                f"Invalid iteration limits: must satisfy 1 <= {self.initial_iterations} <= {self.max_iterations}."
            )

    def iteration_limit(self, round_index: int) -> int:
        """
        Return the iteration limit of a round.

        Parameters
        ----------
        round_index : int
            Number of earlier rounds.
        """
        limit = self.initial_iterations
        for _ in range(round_index):
            if limit >= self.max_iterations:
                break
            limit *= 2
        return min(limit, self.max_iterations)

    @override
    def solve(
        self, problem: L1Problem, targets: Float64Array, round_index: int = 0
    ) -> L1Solution:
        matrix = problem.matrix
        rows, columns = matrix.shape
        values = np.zeros((columns, len(targets.T)))
        if rows == 0 or columns == 0:
            return L1Solution(values, 0, True)
        splits = np.zeros_like(targets)
        duals = np.zeros_like(targets)
        target_norm = float(np.linalg.norm(targets))
        primal_floor = math.sqrt(rows) * self.absolute_tolerance
        dual_floor = math.sqrt(columns) * self.absolute_tolerance
        threshold = 1.0 / self.penalty
        iterations = 0
        for _ in range(self.iteration_limit(round_index)):
            iterations += 1
            values = problem.solve_normal(
                np.asarray(matrix.T @ (targets + splits - duals), dtype=np.float64)
            ).values
            products = np.asarray(matrix @ values, dtype=np.float64)
            relaxed = self.relaxation * products + (1.0 - self.relaxation) * (
                splits + targets
            )
            previous = splits
            shifted = relaxed - targets + duals
            splits = np.sign(shifted) * np.maximum(np.abs(shifted) - threshold, 0.0)
            duals = duals + relaxed - splits - targets
            primal = float(np.linalg.norm(products - splits - targets))
            dual = self.penalty * float(np.linalg.norm(matrix.T @ (splits - previous)))
            primal_threshold = primal_floor + self.relative_tolerance * max(
                target_norm,
                float(np.linalg.norm(products)),
                float(np.linalg.norm(splits)),
            )
            dual_threshold = (
                dual_floor
                + self.relative_tolerance
                * self.penalty
                * float(np.linalg.norm(matrix.T @ duals))
            )
            if primal < primal_threshold and dual < dual_threshold:
                return L1Solution(values, iterations, True)
        return L1Solution(values, iterations, False)
