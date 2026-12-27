from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..robust import (
    CauchyRobustKernel,
    HuberRobustKernel,
    RobustKernel,
    SoftL1RobustKernel,
)
from ..triangulation import TriangulationMethod
from .analysis.rigid_component_finder import RigidComponentFinder
from .constraint_builder import ConstraintBuilder
from .constraint_builders import PointConstraintBuilder
from .position_initializer import PositionInitializer
from .position_initializers import LinearPositionInitializer
from .positioning_measurements import PositioningMeasurements
from .solver.direction_residual import DirectionResidual
from .solver.measurement_rejector import MeasurementRejector


@dataclass(frozen=True)
class GlobalPositioningParameters:
    """
    Settings of :class:`GlobalPositioner`.

    The defaults are GLOMAP's global positioning
    (glomap/estimators/global_positioning.{h,cc}, optimization_base.h, and the
    ``InlierThresholdOptions`` of glomap/types.h) except for the start;
    :meth:`defaults` gives the published settings of the other measurements and
    residuals.

    Parameters
    ----------
    constraints : ConstraintBuilder, default PointConstraintBuilder()
        The measurements to minimize over. GLOMAP's ``constraint_type``
        ``ONLY_POINTS``.
    residual : DirectionResidual, default DirectionResidual.BATA
        Form of the direction residuals. GLOMAP's.
    kernel : RobustKernel, default HuberRobustKernel(0.1)
        Robust kernel of the direction residuals. GLOMAP's ``HuberLoss`` with
        ``thres_loss_function``.
    scale_lower_bound : float, default 1e-5
        Smallest scale of a direction. GLOMAP's bound.
    initializer : PositionInitializer, default LinearPositionInitializer()
        Start of the positions and scales. Not GLOMAP's, which starts at
        random; see :class:`PositionInitializationMethod` for the measurements
        behind the choice.
    max_iterations : int, default 100
        Largest number of Levenberg-Marquardt steps. GLOMAP's
        ``max_num_iterations``.
    function_tolerance : float, default 1e-5
        Relative decrease of the cost below which the solver stops. GLOMAP's
        ``function_tolerance``.
    gradient_tolerance : float, default 1e-10
        Largest entry of the projected gradient below which the solver stops.
        Ceres' default, which GLOMAP keeps.
    is_scale_projected : bool, default True
        Whether the solver sets the free scales to their optimal values after
        every accepted step, a variable projection that GLOMAP does not make;
        see :class:`DirectionSolver`.
    rejection : MeasurementRejector | None, default MeasurementRejector()
        Rays to points that leave the solve while they stay inconsistent with
        it, GLOMAP's later track filter brought forward; None keeps every
        ray, as GLOMAP. See :class:`MeasurementRejector` for the
        measurements behind the default.
    minimum_track_length : int, default 3
        Fewest observations of a point that positioning or triangulation uses.
        GLOMAP's ``min_num_view_per_track``.
    minimum_spread_angle : float, default 1 degree in radians
        Smallest spread of a point's rays for it to count as determined. GLOMAP's
        ``min_triangulation_angle``.
    triangulation_method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        Triangulation of the points that the solve leaves out.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the reduced camera systems.
    rigidity : RigidComponentFinder, default RigidComponentFinder()
        Analysis of the parallel rigid components of the solution.

    Raises
    ------
    ValueError
        If the bound, tolerance, or angle is not positive and finite, the
        iteration limit is negative, or the track length is below 2.
    """

    constraints: ConstraintBuilder = field(default_factory=PointConstraintBuilder)
    residual: DirectionResidual = DirectionResidual.BATA
    kernel: RobustKernel = field(default_factory=lambda: HuberRobustKernel(0.1))
    scale_lower_bound: float = 1e-5
    initializer: PositionInitializer = field(default_factory=LinearPositionInitializer)
    max_iterations: int = 100
    function_tolerance: float = 1e-5
    gradient_tolerance: float = 1e-10
    is_scale_projected: bool = True
    rejection: MeasurementRejector | None = field(default_factory=MeasurementRejector)
    minimum_track_length: int = 3
    minimum_spread_angle: float = math.radians(1.0)
    triangulation_method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )
    rigidity: RigidComponentFinder = field(default_factory=RigidComponentFinder)

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("scale_lower_bound", self.scale_lower_bound),
            ("function_tolerance", self.function_tolerance),
            ("gradient_tolerance", self.gradient_tolerance),
            ("minimum_spread_angle", self.minimum_spread_angle),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if self.max_iterations < 0:
            raise ValueError(
                f"Invalid max_iterations: must not be negative, got {self.max_iterations}."
            )
        if self.minimum_track_length < 2:
            raise ValueError(
                f"Invalid minimum_track_length: must be at least 2, got {self.minimum_track_length}."
            )

    @classmethod
    def defaults(
        cls,
        measurements: PositioningMeasurements,
        residual: DirectionResidual,
        is_exact: bool = False,
    ) -> GlobalPositioningParameters:
        """
        Return the published kernel and scale bound of a measurement and residual choice.

        Parameters
        ----------
        measurements : PositioningMeasurements
            The measurements to minimize over.
        residual : DirectionResidual
            Form of the direction residuals.
        is_exact : bool, default False
            Whether to minimize the cost of every measurement to a function
            tolerance of 1e-8 instead of 1e-5, without rejection: for LUD, a
            convex problem, the linear and the random starts then end at the
            same minimum, median errors of 0.0693 for both on 500 cameras with a
            fifth of the directions outliers instead of 0.068 and 0.070, at
            about three times the steps and the time (23 to 88 steps on 2000
            cameras) for a cost lower by 6e-5 and no smaller error.

        Returns
        -------
        GlobalPositioningParameters
            For BATA residuals a scale bound of 1e-5 (GLOMAP's) and a kernel of
            width 0.1, a residual of unit directions: Huber with points
            (GLOMAP's) and Cauchy with cameras only. The MATLAB code of BATA
            (``BATA.m`` and ``demo.m``, as copied in the BATA-CXX repository of
            Diantao Tu) reweights by ``min(1, 0.1 / r)``, Huber's weights, with
            width 0.1; Cauchy of the same width gave median errors of 0.005 to
            0.013 against Huber's 0.006 to 0.019 on 500 cameras of degree 12 with
            10 and 30 percent outlier directions, three seeds each. For LUD residuals a scale bound of 1, the
            constant of Özyeşil and Singer, and soft L1 of width 1e-3, since
            their paper asks only for ``δ ≪ 1`` in units of the shortest
            baseline. The other settings are the defaults.
        """
        kernel: RobustKernel
        match residual:
            case DirectionResidual.BATA:
                bound = 1e-5
                match measurements:
                    case PositioningMeasurements.CAMERAS:
                        kernel = CauchyRobustKernel(0.1)
                    case (
                        PositioningMeasurements.POINTS
                        | PositioningMeasurements.POINTS_AND_CAMERAS
                    ):
                        kernel = HuberRobustKernel(0.1)
            case DirectionResidual.LUD:
                bound = 1.0
                kernel = SoftL1RobustKernel(1e-3)
        return cls(
            constraints=measurements.build(),
            residual=residual,
            kernel=kernel,
            scale_lower_bound=bound,
            function_tolerance=1e-8 if is_exact else 1e-5,
            rejection=None if is_exact else MeasurementRejector(),
        )
