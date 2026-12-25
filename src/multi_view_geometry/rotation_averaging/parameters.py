from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..robust_kernel import RobustKernel
from .initialization_method import RotationInitializationMethod


@dataclass(frozen=True)
class RotationAveragingParameters:
    """
    Settings of :class:`GlobalRotationAverager`.

    The iteration limits, tolerance, kernel, and width are GLOMAP's
    ``RotationEstimatorOptions`` (glomap/estimators/global_rotation_averaging.h).

    Parameters
    ----------
    initialization : RotationInitializationMethod, default RotationInitializationMethod.CHORDAL
        Source of the starting rotations.
    l1_iterations : int, default 5
        Largest number of L1 steps; 0 skips the stage. GLOMAP's
        ``max_num_l1_iterations``.
    l1_scale : float, default 1e-4
        Residual angle in radians below which the L1 stage is quadratic, so that
        the reweighting stays finite. Not from GLOMAP, which solves each L1 step
        by ADMM instead; small against any noise level that matters.
    irls_iterations : int, default 100
        Largest number of steps of the robust stage; 0 skips it. GLOMAP's
        ``max_num_irls_iterations``.
    kernel : RobustKernel, default RobustKernel.GEMAN_MCCLURE
        Kernel of the robust stage. GLOMAP's ``weight_type``.
    kernel_scale : float, default 5 degrees in radians
        Width of the robust kernel. GLOMAP's ``irls_loss_parameter_sigma``.
    step_tolerance : float, default 1e-3
        Mean rotation in radians of a step below which a stage stops. GLOMAP's
        ``l1_step_convergence_threshold`` and ``irls_step_convergence_threshold``.
    is_weighted : bool, default False
        Whether the measurement weights scale the squared residuals of the
        chordal relaxation and the refinement. GLOMAP's ``use_weight``.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the linear systems.

    Raises
    ------
    ValueError
        If an iteration limit is negative, or a scale or the tolerance is not
        positive and finite.
    """

    initialization: RotationInitializationMethod = RotationInitializationMethod.CHORDAL
    l1_iterations: int = 5
    l1_scale: float = 1e-4
    irls_iterations: int = 100
    kernel: RobustKernel = RobustKernel.GEMAN_MCCLURE
    kernel_scale: float = math.radians(5.0)
    step_tolerance: float = 1e-3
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
            ("l1_scale", self.l1_scale),
            ("kernel_scale", self.kernel_scale),
            ("step_tolerance", self.step_tolerance),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
