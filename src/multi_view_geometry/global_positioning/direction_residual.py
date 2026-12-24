from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra


class DirectionResidual(Enum):
    """
    Residual between a measured unit direction v and the difference Δ of two positions.

    Each measurement has its own free scale s, which absorbs the unknown distance,
    so that only the angle between v and Δ is penalized.

    Attributes
    ----------
    BATA : DirectionResidual
        ``v − s Δ`` with ``s ≥ 0`` (Zhuang, Cheong, and Lee, "Baseline Desensitizing
        in Translation Averaging", CVPR 2018), the residual of GLOMAP's global
        positioning. At the optimal s its norm is ``sin θ`` for an angle θ below
        90 degrees and 1 beyond, whatever the distance, so far and near
        measurements count alike. Scaling every Δ by α and s by 1/α leaves it
        unchanged: one scale per component is fixed as the gauge.
    LUD : DirectionResidual
        ``Δ − s v`` with ``s ≥ 1``: the least unsquared deviations of Özyeşil and
        Singer ("Robust Camera Location Estimation by Convex Programming", CVPR
        2015). Linear in the positions and scales, so its robust L1 sum is convex
        and its minimum does not depend on the start; the bound on s fixes the
        scale. Its norm grows with the distance, ``|Δ| sin θ``, so far
        measurements dominate.
    """

    BATA = "bata"
    LUD = "lud"

    @property
    def is_scale_invariant(self) -> bool:
        """
        Whether scaling all positions leaves the residuals unchanged.

        Returns
        -------
        bool
            ``True`` only for BATA, which needs one fixed scale per component.
        """
        match self:
            case DirectionResidual.BATA:
                return True
            case DirectionResidual.LUD:
                return False

    @property
    def default_scale_lower_bound(self) -> float:
        """
        Return the default lower bound of the scales.

        Returns
        -------
        float
            1e-5 for BATA, GLOMAP's bound in its global positioning
            (glomap/estimators/global_positioning.cc), and 1 for LUD, the constant
            of Özyeşil and Singer.
        """
        match self:
            case DirectionResidual.BATA:
                return 1e-5
            case DirectionResidual.LUD:
                return 1.0

    def residuals(
        self, directions: Float64Array, differences: Float64Array, scales: Float64Array
    ) -> Float64Array:
        """Return the residuals (E, 3) of directions, differences ``x_b − x_a``, and scales (E,)."""
        match self:
            case DirectionResidual.BATA:
                return directions - scales[:, np.newaxis] * differences
            case DirectionResidual.LUD:
                return differences - scales[:, np.newaxis] * directions

    def scale_jacobians(
        self, directions: Float64Array, differences: Float64Array
    ) -> Float64Array:
        """Return the derivatives (E, 3) of the residuals with respect to the scales."""
        match self:
            case DirectionResidual.BATA:
                return -differences
            case DirectionResidual.LUD:
                return -directions

    def position_factors(self, scales: Float64Array) -> Float64Array:
        """
        Return q with ``∂r/∂x_a = q I`` and ``∂r/∂x_b = −q I``, shape (E,).

        Parameters
        ----------
        scales : Float64Array
            Scales with shape (E,).
        """
        match self:
            case DirectionResidual.BATA:
                return scales.copy()
            case DirectionResidual.LUD:
                return np.full_like(scales, -1.0)

    def optimal_scales(
        self, directions: Float64Array, differences: Float64Array, lower_bound: float
    ) -> Float64Array:
        """
        Return the scales (E,) that minimize each residual norm for fixed positions.

        Parameters
        ----------
        directions : Float64Array
            Unit directions with shape (E, 3).
        differences : Float64Array
            Position differences with shape (E, 3).
        lower_bound : float
            Smallest allowed scale.
        """
        projections = LinearAlgebra.dot(directions, differences)
        match self:
            case DirectionResidual.BATA:
                squared = LinearAlgebra.dot(differences, differences)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratios = projections / squared
                return np.maximum(
                    np.where(squared > 0.0, ratios, lower_bound), lower_bound
                )
            case DirectionResidual.LUD:
                return np.maximum(projections, lower_bound)
