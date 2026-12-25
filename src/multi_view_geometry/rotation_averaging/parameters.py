from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..least_absolute_deviations import AdmmL1Solver, L1Solver
from ..linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..robust import GemanMcClureRobustKernel, RobustKernel
from .initialization_method import RotationInitializationMethod


@dataclass(frozen=True)
class RotationAveragingParameters:
    """
    Settings of :class:`GlobalRotationAverager`.

    The iteration limits, tolerances, kernel, and L1 solver are GLOMAP's
    ``RotationEstimatorOptions`` and ``SolveL1Regression``
    (glomap/estimators/global_rotation_averaging.{h,cc}).

    Parameters
    ----------
    initialization : RotationInitializationMethod, default RotationInitializationMethod.CHORDAL
        Source of the starting rotations.
    l1_iterations : int, default 10
        Largest number of linearizations of the L1 stage, each solved by the L1
        solver; 0 skips the stage. GLOMAP's ``max_num_l1_iterations`` is 5.
        Measured on random view graphs of degree 12 with 2 degrees of noise and
        40% outliers, 10 left 36, 30, and 23 of 2000 cameras off by more than 10
        degrees on three seeds where 5 left 81, 31, and 25, for twice the time
        of the stage (2.3 s instead of 1.1 s); with 500 cameras both left 6 to
        14. Most cameras still off have no more inlier than outlier
        measurements.
    l1_solver : L1Solver, default AdmmL1Solver()
        Solver of each linearization of the L1 stage. GLOMAP solves them by
        COLMAP's ADMM, with the iteration limits of :class:`AdmmL1Solver`.
    l1_step_tolerance : float, default 1e-3
        Mean rotation in radians of a step below which the L1 stage stops.
        GLOMAP's ``l1_step_convergence_threshold``.
    irls_iterations : int, default 100
        Largest number of steps of the reweighted stage; 0 skips it. GLOMAP's
        ``max_num_irls_iterations``.
    kernel : RobustKernel, default GemanMcClureRobustKernel(5 degrees in radians)
        Kernel of the reweighted stage, of residual angles in radians. GLOMAP's
        ``weight_type`` and ``irls_loss_parameter_sigma``.
    irls_step_tolerance : float, default 1e-3
        Mean rotation in radians of a step below which the reweighted stage
        stops. GLOMAP's ``irls_step_convergence_threshold``.
    is_weighted : bool, default False
        Whether the measurement weights scale the residuals of the chordal
        relaxation and the refinement. GLOMAP's ``use_weight``.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the linear systems.

    Raises
    ------
    ValueError
        If an iteration limit is negative, or a tolerance is not positive and
        finite.
    """

    initialization: RotationInitializationMethod = RotationInitializationMethod.CHORDAL
    l1_iterations: int = 10
    l1_solver: L1Solver = field(default_factory=AdmmL1Solver)
    l1_step_tolerance: float = 1e-3
    irls_iterations: int = 100
    kernel: RobustKernel = field(
        default_factory=lambda: GemanMcClureRobustKernel(math.radians(5.0))
    )
    irls_step_tolerance: float = 1e-3
    is_weighted: bool = False
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, iterations in (
            ("l1_iterations", self.l1_iterations),
            ("irls_iterations", self.irls_iterations),
        ):
            if iterations < 0:
                raise ValueError(
                    f"Invalid {name}: must not be negative, got {iterations}."
                )
        for name, value in (
            ("l1_step_tolerance", self.l1_step_tolerance),
            ("irls_step_tolerance", self.irls_step_tolerance),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
