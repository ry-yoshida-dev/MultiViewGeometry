from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..robust_kernel import RobustKernel
from ..triangulation import TriangulationMethod
from .initialization_method import PositionInitializationMethod


@dataclass(frozen=True)
class GlobalPositioningParameters:
    """
    Settings of a :class:`GlobalPositioner`, shared by all methods.

    The solver limits, start, and track filter are GLOMAP's
    (glomap/estimators/global_positioning.h, optimization_base.h, and the
    ``InlierThresholdOptions`` of glomap/types.h).

    Parameters
    ----------
    initialization : PositionInitializationMethod, default PositionInitializationMethod.LINEAR
        Source of the starting positions. Not GLOMAP's, which starts at random;
        see the member docstrings for the measurements behind the choice.
    initialization_iterations : int, default 10
        L1 reweightings of the linear start. BATA's convex initialization
        (Zhuang et al., 2018) runs 10 on synthetic scenes. Measured here, they
        keep 20-30% outlier directions from spoiling translation averaging and
        help joint positioning with tracks of six views and 10% outlier rays;
        with tracks of four views, 0 gave the better start.
    kernel : RobustKernel, optional
        Robust kernel of the direction residuals. None takes the method's
        ``default_kernel``.
    kernel_scale : float, optional
        Width of the kernel. None takes the method's ``default_kernel_scale``.
    scale_lower_bound : float, optional
        Smallest scale of a direction. None takes the residual's
        ``default_scale_lower_bound``.
    max_iterations : int, default 100
        Largest number of Levenberg-Marquardt steps. GLOMAP's
        ``max_num_iterations``.
    function_tolerance : float, default 1e-5
        Relative decrease of the cost below which the solver stops. GLOMAP's
        ``function_tolerance``.
    initial_extent : float, default 100
        Half-width of the cube the random start draws positions from. GLOMAP's
        ``100 * RandVector3d(-1, 1)``.
    seed : int, default 1
        Seed of the random start. GLOMAP's ``seed``.
    minimum_track_length : int, default 3
        Fewest observations of a point that positioning or triangulation uses.
        GLOMAP's ``min_num_view_per_track``.
    minimum_spread_angle : float, default 1 degree in radians
        Smallest spread of a point's rays for it to count as determined. GLOMAP's
        ``min_triangulation_angle``.
    triangulation_method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        Triangulation of the points after translation averaging.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the reduced camera systems.

    Raises
    ------
    ValueError
        If a width, bound, tolerance, extent, or angle is not positive and finite,
        an iteration limit is negative, or the track length is below 2.
    """

    initialization: PositionInitializationMethod = PositionInitializationMethod.LINEAR
    initialization_iterations: int = 10
    kernel: RobustKernel | None = None
    kernel_scale: float | None = None
    scale_lower_bound: float | None = None
    max_iterations: int = 100
    function_tolerance: float = 1e-5
    initial_extent: float = 100.0
    seed: int = 1
    minimum_track_length: int = 3
    minimum_spread_angle: float = math.radians(1.0)
    triangulation_method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        values: list[tuple[str, float | None]] = [
            ("kernel_scale", self.kernel_scale),
            ("scale_lower_bound", self.scale_lower_bound),
            ("function_tolerance", self.function_tolerance),
            ("initial_extent", self.initial_extent),
            ("minimum_spread_angle", self.minimum_spread_angle),
        ]
        for name, value in values:
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        for name, iterations in (
            ("initialization_iterations", self.initialization_iterations),
            ("max_iterations", self.max_iterations),
        ):
            if iterations < 0:
                raise ValueError(
                    f"Invalid {name}: must not be negative, got {iterations}."
                )
        if self.minimum_track_length < 2:
            raise ValueError(
                f"Invalid minimum_track_length: must be at least 2, got {self.minimum_track_length}."
            )
