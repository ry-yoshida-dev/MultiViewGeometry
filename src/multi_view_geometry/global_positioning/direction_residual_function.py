from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array


class DirectionResidualFunction(ABC):
    """
    Residual between a measured unit direction v and the difference Δ of two positions.

    Each measurement has its own free scale s, which absorbs the unknown
    distance, so that only the angle between v and Δ is penalized. The residual
    is linear in Δ for a fixed scale: ``∂r/∂x_a = q I`` and ``∂r/∂x_b = −q I``
    for ``Δ = x_b − x_a``.
    """

    @property
    @abstractmethod
    def is_scale_invariant(self) -> bool:
        """Whether scaling all positions, with the scales, leaves the residuals unchanged."""

    @abstractmethod
    def residuals(
        self, directions: Float64Array, differences: Float64Array, scales: Float64Array
    ) -> Float64Array:
        """
        Return the residuals of each measurement, (E, 3).

        Parameters
        ----------
        directions : Float64Array
            Unit directions v with shape (E, 3).
        differences : Float64Array
            Position differences ``Δ = x_b − x_a`` with shape (E, 3).
        scales : Float64Array
            Scales s with shape (E,).
        """

    @abstractmethod
    def scale_jacobians(
        self, directions: Float64Array, differences: Float64Array
    ) -> Float64Array:
        """Return the derivatives (E, 3) of the residuals with respect to the scales."""

    @abstractmethod
    def position_factors(self, scales: Float64Array) -> Float64Array:
        """Return q with ``∂r/∂x_a = q I`` and ``∂r/∂x_b = −q I``, shape (E,)."""

    @abstractmethod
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

    @abstractmethod
    def rescaled(self, scales: Float64Array, factors: Float64Array) -> Float64Array:
        """
        Return the scales that keep the residuals when the positions are multiplied.

        Parameters
        ----------
        scales : Float64Array
            Scales with shape (E,).
        factors : Float64Array
            Factor multiplying the positions of each measurement, (E,).
        """
