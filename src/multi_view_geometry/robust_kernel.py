from enum import Enum

import numpy as np
from array_type import Float64Array


class RobustKernel(Enum):
    """
    Function ρ of a squared residual norm s that a robust least-squares problem sums.

    Every kernel is scaled by a width c and normalized so that ``ρ(s) ≈ s`` near
    zero: ``ρ(0) = 0`` and ``ρ'(0) = 1``. Iteratively reweighted least squares
    and Levenberg-Marquardt weight each residual by ``ρ'(s)``, which is 1 for
    small residuals and shrinks for those beyond c.

    Attributes
    ----------
    SQUARED : RobustKernel
        ``ρ(s) = s``: plain least squares, optimal for Gaussian noise and broken by
        a single gross outlier. Ignores the width.
    HUBER : RobustKernel
        ``ρ(s) = s`` up to ``c²`` and ``2c√s − c²`` beyond: convex, quadratic for
        inliers and linear for outliers, so it never ignores an observation. The
        kernel of GLOMAP's global positioning.
    SOFT_L1 : RobustKernel
        ``ρ(s) = 2c² (√(1 + s / c²) − 1)``: a smooth L1 norm, convex, linear in the
        residual beyond c. With a small width it is the least unsquared deviations
        of Özyeşil and Singer (2015), whose reweighting ``(|r|² + δ)^(-1/2)`` it
        equals up to a constant for ``δ = c²``.
    CAUCHY : RobustKernel
        ``ρ(s) = c² log(1 + s / c²)``: not convex, its influence redescends slowly,
        so outliers keep a small weight. The kernel BATA (Zhuang et al., 2018)
        reports as best.
    GEMAN_MCCLURE : RobustKernel
        ``ρ(s) = s c² / (s + c²)``: bounded, so an outlier's cost saturates and its
        weight ``c⁴ / (s + c²)²`` falls quickly to zero. The most robust, and the
        most dependent on a good start; the kernel of the rotation averaging of
        Chatterjee and Govindu (2018) and GLOMAP.
    """

    SQUARED = "squared"
    HUBER = "huber"
    SOFT_L1 = "soft_l1"
    CAUCHY = "cauchy"
    GEMAN_MCCLURE = "geman_mcclure"

    @property
    def is_convex(self) -> bool:
        """
        Whether ``ρ(|r|²)`` is a convex function of the residual r.

        Returns
        -------
        bool
            ``True`` for squared, Huber, and soft L1.
        """
        match self:
            case RobustKernel.SQUARED | RobustKernel.HUBER | RobustKernel.SOFT_L1:
                return True
            case RobustKernel.CAUCHY | RobustKernel.GEMAN_MCCLURE:
                return False

    @property
    def is_robust(self) -> bool:
        """
        Whether the weight of a residual decreases as it grows.

        Returns
        -------
        bool
            ``False`` only for the squared kernel.
        """
        return self is not RobustKernel.SQUARED

    def costs(self, squared_norms: Float64Array, scale: float) -> Float64Array:
        """
        Return ``ρ(s)`` of squared residual norms of any shape.

        Parameters
        ----------
        squared_norms : Float64Array
            Non-negative squared norms s.
        scale : float
            Positive width c, in the units of the residual.
        """
        squared_scale = scale * scale
        match self:
            case RobustKernel.SQUARED:
                return squared_norms.copy()
            case RobustKernel.HUBER:
                roots = np.sqrt(np.maximum(squared_norms, squared_scale))
                return np.where(
                    squared_norms <= squared_scale,
                    squared_norms,
                    2.0 * scale * roots - squared_scale,
                )
            case RobustKernel.SOFT_L1:
                ratios = squared_norms / squared_scale
                # 2 c² (√(1 + x) − 1) written as 2 c² x / (√(1 + x) + 1) without cancellation.
                return 2.0 * squared_norms / (np.sqrt(1.0 + ratios) + 1.0)
            case RobustKernel.CAUCHY:
                return squared_scale * np.log1p(squared_norms / squared_scale)
            case RobustKernel.GEMAN_MCCLURE:
                return squared_norms * squared_scale / (squared_norms + squared_scale)

    def weights(self, squared_norms: Float64Array, scale: float) -> Float64Array:
        """
        Return the reweighting factors ``ρ'(s)`` of squared residual norms, in (0, 1].

        Parameters
        ----------
        squared_norms : Float64Array
            Non-negative squared norms s.
        scale : float
            Positive width c, in the units of the residual.
        """
        squared_scale = scale * scale
        match self:
            case RobustKernel.SQUARED:
                return np.ones_like(squared_norms)
            case RobustKernel.HUBER:
                roots = np.sqrt(np.maximum(squared_norms, squared_scale))
                return np.where(squared_norms <= squared_scale, 1.0, scale / roots)
            case RobustKernel.SOFT_L1:
                return 1.0 / np.sqrt(1.0 + squared_norms / squared_scale)
            case RobustKernel.CAUCHY:
                return 1.0 / (1.0 + squared_norms / squared_scale)
            case RobustKernel.GEMAN_MCCLURE:
                ratios = 1.0 + squared_norms / squared_scale
                return 1.0 / (ratios * ratios)
