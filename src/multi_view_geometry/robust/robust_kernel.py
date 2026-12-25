from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array


class RobustKernel(ABC):
    """
    Function ρ of a squared residual norm s that a robust least-squares problem sums.

    Every kernel is normalized so that ``ρ(s) ≈ s`` near zero: ``ρ(0) = 0`` and
    ``ρ'(0) = 1``. Iteratively reweighted least squares weights each residual by
    ``ρ'(s)``, which is 1 for small residuals and shrinks for large ones.
    """

    @property
    @abstractmethod
    def is_convex(self) -> bool:
        """Whether ``ρ(|r|²)`` is a convex function of the residual r."""

    @property
    def is_robust(self) -> bool:
        """Whether the weight of a residual decreases as it grows."""
        return True

    @abstractmethod
    def costs(self, squared_norms: Float64Array) -> Float64Array:
        """
        Return ``ρ(s)`` of squared residual norms of any shape.

        Parameters
        ----------
        squared_norms : Float64Array
            Non-negative squared norms s.
        """

    @abstractmethod
    def weights(self, squared_norms: Float64Array) -> Float64Array:
        """
        Return the reweighting factors ``ρ'(s)`` of squared residual norms, in (0, 1].

        Parameters
        ----------
        squared_norms : Float64Array
            Non-negative squared norms s.
        """
