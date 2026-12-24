from __future__ import annotations

from enum import Enum

from ..robust_kernel import RobustKernel
from .direction_residual import DirectionResidual
from .direction_solver import DirectionSolver
from .global_positioner import GlobalPositioner
from .global_positioners import (
    JointGlobalPositioner,
    TranslationAveragingGlobalPositioner,
)
from .parameters import GlobalPositioningParameters


class GlobalPositioningMethod(Enum):
    """
    How camera centers and points are found once the rotations are known.

    Attributes
    ----------
    JOINT : GlobalPositioningMethod
        GLOMAP's global positioning (Pan et al., "Global Structure-from-Motion
        Revisited", ECCV 2024): cameras and points together from the observation
        rays, each ray with its own scale, by the BATA residual under a Huber
        kernel. Points tie every camera to many others, so
        cameras on a line, pure forward motion, and pairs with tiny baselines
        are still positioned, and wrong relative translations cannot mislead it.
        Costs grow with the observations. The default.
    BATA : GlobalPositioningMethod
        Translation averaging by the BATA residual (Zhuang, Cheong, and Lee, CVPR
        2018) under a Cauchy kernel, then triangulation of the points. Only the camera graph enters, so it is fast, but it needs
        every camera's relative directions to spread over more than a line and
        trusts the relative translations of two-view geometry.
    LUD : GlobalPositioningMethod
        Translation averaging by least unsquared deviations (Özyeşil and Singer,
        CVPR 2015), then triangulation. Convex, so its result does not depend on
        the start, but its residual grows with the baseline, so long baselines
        dominate and short ones are positioned poorly. A reference for BATA.
    """

    JOINT = "joint"
    BATA = "bata"
    LUD = "lud"

    @property
    def is_translation_averaging(self) -> bool:
        """
        Whether the cameras are positioned from relative directions alone.

        Returns
        -------
        bool
            ``True`` for BATA and LUD, which need ``RelativeDirections`` and use
            observations only to triangulate the points.
        """
        match self:
            case GlobalPositioningMethod.JOINT:
                return False
            case GlobalPositioningMethod.BATA | GlobalPositioningMethod.LUD:
                return True

    @property
    def residual(self) -> DirectionResidual:
        """
        Return the form of the direction residuals.

        Returns
        -------
        DirectionResidual
            BATA for the joint method and BATA, LUD for LUD.
        """
        match self:
            case GlobalPositioningMethod.JOINT | GlobalPositioningMethod.BATA:
                return DirectionResidual.BATA
            case GlobalPositioningMethod.LUD:
                return DirectionResidual.LUD

    @property
    def default_kernel(self) -> RobustKernel:
        """
        Return the robust kernel the method was published with.

        Returns
        -------
        RobustKernel
            Huber for the joint method (GLOMAP's ``GlobalPositionerOptions``),
            Cauchy for BATA (the best of the paper's kernels), and soft L1 for LUD.
        """
        match self:
            case GlobalPositioningMethod.JOINT:
                return RobustKernel.HUBER
            case GlobalPositioningMethod.BATA:
                return RobustKernel.CAUCHY
            case GlobalPositioningMethod.LUD:
                return RobustKernel.SOFT_L1

    @property
    def default_kernel_scale(self) -> float:
        """
        Return the default width of the robust kernel.

        Returns
        -------
        float
            0.1 for the joint method (GLOMAP's ``thres_loss_function``) and BATA
            (the paper's Cauchy width α), both residuals of unit directions; 1e-3
            for LUD, whose paper asks only for ``δ ≪ 1`` in units of the shortest
            baseline.
        """
        match self:
            case GlobalPositioningMethod.JOINT | GlobalPositioningMethod.BATA:
                return 0.1
            case GlobalPositioningMethod.LUD:
                return 1e-3

    def build(
        self, parameters: GlobalPositioningParameters | None = None
    ) -> GlobalPositioner:
        """
        Create the positioner of this method.

        Parameters
        ----------
        parameters : GlobalPositioningParameters, optional
            Settings of the positioning; a kernel, width, or scale bound left
            unset takes this method's default. Defaults to
            ``GlobalPositioningParameters()``.
        """
        settings = GlobalPositioningParameters() if parameters is None else parameters
        residual = self.residual
        solver = DirectionSolver(
            residual=residual,
            kernel=self.default_kernel if settings.kernel is None else settings.kernel,
            kernel_scale=(
                self.default_kernel_scale
                if settings.kernel_scale is None
                else settings.kernel_scale
            ),
            scale_lower_bound=(
                residual.default_scale_lower_bound
                if settings.scale_lower_bound is None
                else settings.scale_lower_bound
            ),
            max_iterations=settings.max_iterations,
            function_tolerance=settings.function_tolerance,
            linear_solver=settings.linear_solver,
        )
        initializer = settings.initialization.build(
            settings.initialization_iterations,
            settings.initial_extent,
            settings.seed,
            settings.linear_solver,
        )
        match self:
            case GlobalPositioningMethod.JOINT:
                return JointGlobalPositioner(solver, initializer, settings)
            case GlobalPositioningMethod.BATA | GlobalPositioningMethod.LUD:
                return TranslationAveragingGlobalPositioner(
                    solver, initializer, settings
                )
