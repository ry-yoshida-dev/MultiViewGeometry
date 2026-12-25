from __future__ import annotations

from enum import Enum

from .robust_kernel import RobustKernel
from .scaled_robust_kernels import (
    CauchyRobustKernel,
    GemanMcClureRobustKernel,
    HalfNormRobustKernel,
    HuberRobustKernel,
    SoftL1RobustKernel,
)
from .squared import SquaredRobustKernel


class RobustKernelMethod(Enum):
    """
    Choice of a robust kernel.

    Attributes
    ----------
    SQUARED : RobustKernelMethod
        :class:`SquaredRobustKernel`: plain least squares, without a width.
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

    @property
    def is_scaled(self) -> bool:
        """Return whether the kernel has a width."""
        return self is not RobustKernelMethod.SQUARED

    def build(self, scale: float | None = None) -> RobustKernel:
        """
        Create the kernel of this method.

        Parameters
        ----------
        scale : float | None, default None
            Positive width of the kernel, in the units of the residual; given
            exactly when the kernel has one.

        Raises
        ------
        ValueError
            If a width is missing, given to the squared kernel, or not positive
            and finite.
        """
        if scale is None:
            if self.is_scaled:
                raise ValueError(
                    f"Invalid scale: the {self.value} kernel needs a width."
                )
            return SquaredRobustKernel()
        match self:
            case RobustKernelMethod.SQUARED:
                raise ValueError("Invalid scale: the squared kernel has no width.")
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
