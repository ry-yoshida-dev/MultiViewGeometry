from __future__ import annotations

from typing import Protocol

from array_type import Float64Array

from .linearization import Linearization


class RefinableModel(Protocol):
    """
    A solver whose models :class:`WeightedModelRefiner` can fit to weighted rows.

    Parameters are flat rows with shape (P,), or (K, P) for K models, and change
    through ``degrees_of_freedom`` local coordinates.
    """

    @property
    def sample_size(self) -> int:
        """Return the number of rows in a minimal sample."""
        ...

    @property
    def degrees_of_freedom(self) -> int:
        """Return the number D of local coordinates of a model."""
        ...

    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """Return the parameters (K, P) of every model of samples (B, m, 6)."""
        ...

    def refinement_residuals(
        self, parameters: Float64Array, rows: Float64Array
    ) -> Float64Array:
        """
        Return smooth residual vectors with shape (K, N, C) for parameters (K, P).

        Their squared norms are minimized; they vanish for noise-free rows.
        """
        ...

    def linearize(self, parameters: Float64Array, rows: Float64Array) -> Linearization:
        """
        Return the residuals (N, C) of one model (P,) and their Jacobians (N, C, D).

        The residuals equal :meth:`refinement_residuals`, and the Jacobians are
        taken with respect to the steps of :meth:`retract` at zero.
        """
        ...

    def retract(self, parameters: Float64Array, steps: Float64Array) -> Float64Array:
        """Move one model (P,) by local steps (S, D), returning parameters (S, P)."""
        ...
