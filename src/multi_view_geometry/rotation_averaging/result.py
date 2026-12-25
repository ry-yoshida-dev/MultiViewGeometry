from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray


@dataclass(frozen=True, eq=False)
class RotationAveragingResult:
    """
    Absolute rotations of the cameras, with how well they explain the measurements.

    Each connected component of the camera graph has its own gauge: the rotation
    of its smallest camera is the identity, and rotations of different components
    are not related to each other.

    Parameters
    ----------
    rotations : Float64Array
        Absolute rotations ``R_i`` with shape (N, 3, 3), mapping world directions
        into each camera's frame; NaN for cameras without measurements.
    component_indices : IntegerArray
        Connected component of each camera, with shape (N,), numbered in the
        order of their smallest camera; -1 for cameras without measurements.
    residual_angles : Float64Array
        Angle in radians of ``R_j^T R_ij R_i`` for each measurement, (E,): how far
        the averaged rotations are from it.
    l1_iterations : int
        Linearizations of the L1 stage.
    l1_solver_iterations : int
        Iterations of the L1 solver, summed over the linearizations.
    l1_costs : Float64Array
        L1 cost ``Σ |w φ|`` over all entries of the residuals before each
        linearization of the L1 stage and after the last, (l1_iterations + 1,),
        empty if the stage did not run.
    irls_iterations : int
        Steps of the robust stage.
    is_converged : bool
        Whether the last refinement stage that ran stopped by its step tolerance
        rather than its iteration limit.
    """

    rotations: Float64Array
    component_indices: IntegerArray
    residual_angles: Float64Array
    l1_iterations: int
    l1_solver_iterations: int
    l1_costs: Float64Array
    irls_iterations: int
    is_converged: bool

    @property
    def is_estimated(self) -> BoolArray:
        """Return whether each camera has a rotation, (N,)."""
        return np.greater_equal(self.component_indices, 0)

    @property
    def component_count(self) -> int:
        """Return the number of connected components."""
        return (
            int(self.component_indices.max()) + 1 if self.component_indices.size else 0
        )

    def inlier_mask(self, max_residual_angle: float) -> BoolArray:
        """
        Return whether each measurement agrees with the averaged rotations, (E,).

        Parameters
        ----------
        max_residual_angle : float
            Largest residual angle in radians of an inlier; GLOMAP keeps
            measurements within 10 degrees between its two averagings.
        """
        return np.less_equal(self.residual_angles, max_residual_angle)
