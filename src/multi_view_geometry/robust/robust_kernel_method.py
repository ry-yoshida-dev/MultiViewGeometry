from __future__ import annotations

from enum import Enum

from .robust_kernel import RobustKernel
from .robust_kernels import (
    CauchyRobustKernel,
    GemanMcClureRobustKernel,
    HalfNormRobustKernel,
    HuberRobustKernel,
    SoftL1RobustKernel,
    SquaredRobustKernel,
)


class RobustKernelMethod(Enum):
    """
    Choice of a robust kernel.

    Attributes
    ----------
    SQUARED : RobustKernelMethod
        :class:`SquaredRobustKernel`: plain least squares; ignores the width.
    HUBER : RobustKernelMethod
        :class:`HuberRobustKernel`: convex, linear beyond the width.
    SOFT_L1 : RobustKernelMethod
        :class:`SoftL1RobustKernel`: convex smooth L1 norm.
    CAUCHY : RobustKernelMethod
        :class:`CauchyRobustKernel`: slowly redescending.
    GEMAN_MCCLURE : RobustKernelMethod
        :class:`GemanMcClureRobustKernel`: bounded cost.
    HALF_NORM : RobustKernelMethod
        :class:`HalfNormRobustKernel`: smooth ℓ½ norm.
    """

    SQUARED = "squared"
    HUBER = "huber"
    SOFT_L1 = "soft_l1"
    CAUCHY = "cauchy"
    GEMAN_MCCLURE = "geman_mcclure"
    HALF_NORM = "half_norm"

    def build(self, scale: float) -> RobustKernel:
        """
        Create the kernel of this method.

        Parameters
        ----------
        scale : float
            Positive width of the kernel, in the units of the residual.

        Raises
        ------
        ValueError
            If the width is not positive and finite.
        """
        match self:
            case RobustKernelMethod.SQUARED:
                return SquaredRobustKernel()
            case RobustKernelMethod.HUBER:
                return HuberRobustKernel(scale)
            case RobustKernelMethod.SOFT_L1:
                return SoftL1RobustKernel(scale)
            case RobustKernelMethod.CAUCHY:
                return CauchyRobustKernel(scale)
            case RobustKernelMethod.GEMAN_MCCLURE:
                return GemanMcClureRobustKernel(scale)
            case RobustKernelMethod.HALF_NORM:
                return HalfNormRobustKernel(scale)
