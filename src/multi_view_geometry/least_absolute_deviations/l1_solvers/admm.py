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
    (glomap/estimators/global_rotation_averaging.cc, ``SolveL1Regression``),
    which takes effect because COLMAP's solver keeps a reference to the options
    (``const Options& options_`` in colmap/optim/least_absolute_deviations.h)
    rather than a copy; the other defaults are COLMAP's.

    Warm starts and residual balancing, both optional, did not help rotation
    averaging: on 2000 cameras of degree 12
    with 40% outliers, three seeds, warm starts left 40, 35, and 24 cameras
    off by more than 10 degrees where cold starts left 36, 30, and 23, at the
    same L1 costs to 0.1 percent, and residual balancing never changed the
    penalty, the two residual norms staying within a factor of 10. The rounds
    end at their iteration limits either way; the L1 cost still decreases
    monotonically and levels off, which the stage's cost tolerance measures.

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
    is_warm_started : bool, default False
        Whether a round starts from the scaled dual variables and penalty that
        the previous round ended with, and from the splitting of its own zero
        solution, ``z = −B``, rather than from zeros as COLMAP does. Not in
        GLOMAP.
    is_penalty_adapted : bool, default False
        Whether the penalty follows Boyd et al.'s residual balancing (section
        3.4.1): multiplied by the factor when the primal residual norm exceeds
        the balance times the dual one, divided by it in the opposite case.
        For least absolute deviations the solution update does not involve the
        penalty, so the factorization stays valid. Not in GLOMAP.
    penalty_balance : float, default 10.0
        Ratio of the residual norms that changes the penalty; Boyd et al.'s μ.
    penalty_factor : float, default 2.0
        Factor of a change of the penalty; Boyd et al.'s τ.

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
    is_warm_started: bool = False
    is_penalty_adapted: bool = False
    penalty_balance: float = 10.0
    penalty_factor: float = 2.0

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
        for name, value in (
            ("penalty_balance", self.penalty_balance),
            ("penalty_factor", self.penalty_factor),
        ):
            if not (math.isfinite(value) and value > 1.0):
                raise ValueError(
                    f"Invalid {name}: must be finite and above 1, got {value}."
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
        self,
        problem: L1Problem,
        targets: Float64Array,
        round_index: int = 0,
        previous: L1Solution | None = None,
    ) -> L1Solution:
        matrix = problem.matrix
        rows, columns = matrix.shape
        values = np.zeros((columns, len(targets.T)))
        penalty = self.penalty
        if rows == 0 or columns == 0:
            return L1Solution(values, 0, True, np.zeros_like(targets), penalty)
        splits = np.zeros_like(targets)
        duals = np.zeros_like(targets)
        if (
            self.is_warm_started
            and previous is not None
            and previous.duals is not None
            and previous.penalty is not None
            and previous.duals.shape == targets.shape
        ):
            splits = -targets
            duals = previous.duals.copy()
            penalty = previous.penalty
        target_norm = float(np.linalg.norm(targets))
        primal_floor = math.sqrt(rows) * self.absolute_tolerance
        dual_floor = math.sqrt(columns) * self.absolute_tolerance
        iterations = 0
        is_converged = False
        for _ in range(self.iteration_limit(round_index)):
            iterations += 1
            values = problem.solve_normal(
                np.asarray(matrix.T @ (targets + splits - duals), dtype=np.float64)
            ).values
            products = np.asarray(matrix @ values, dtype=np.float64)
            relaxed = self.relaxation * products + (1.0 - self.relaxation) * (
                splits + targets
            )
            previous_splits = splits
            shifted = relaxed - targets + duals
            splits = np.sign(shifted) * np.maximum(np.abs(shifted) - 1.0 / penalty, 0.0)
            duals = duals + relaxed - splits - targets
            primal = float(np.linalg.norm(products - splits - targets))
            dual = penalty * float(
                np.linalg.norm(matrix.T @ (splits - previous_splits))
            )
            primal_threshold = primal_floor + self.relative_tolerance * max(
                target_norm,
                float(np.linalg.norm(products)),
                float(np.linalg.norm(splits)),
            )
            dual_threshold = dual_floor + self.relative_tolerance * penalty * float(
                np.linalg.norm(matrix.T @ duals)
            )
            if primal < primal_threshold and dual < dual_threshold:
                is_converged = True
                break
            if self.is_penalty_adapted:
                # The scaled duals u = y / ρ follow the penalty.
                if primal > self.penalty_balance * dual:
                    penalty *= self.penalty_factor
                    duals = duals / self.penalty_factor
                elif dual > self.penalty_balance * primal:
                    penalty /= self.penalty_factor
                    duals = duals * self.penalty_factor
        return L1Solution(values, iterations, is_converged, duals, penalty)
