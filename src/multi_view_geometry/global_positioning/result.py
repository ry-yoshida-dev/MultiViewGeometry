from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array, IntegerArray


@dataclass(frozen=True, eq=False)
class GlobalPositions:
    """
    Camera centers and points in a common frame, known up to a similarity.

    The rotations are those the rays were rotated with; positioning fixes the
    remaining translation and scale per parallel rigid component: the positioned
    cameras of each component have their centroid at the origin and a
    root-mean-square distance of 1 from it. Components are not related to each
    other.

    Parameters
    ----------
    centers : Float64Array
        Camera centers with shape (N, 3); NaN for cameras that no measurement
        positions.
    points : Float64Array
        Points with shape (P, 3); NaN for points that are not positioned, such
        as those with too few observations.
    is_camera_determined : BoolArray
        Whether each camera's measurements fix its position, (N,): it is
        positioned, its directions spread over more than a line, and its rigid
        component holds other cameras.
    is_point_determined : BoolArray
        Whether each point's rays fix its position, (P,): it is positioned, in
        front of its cameras where it was triangulated, and its rays spread by
        at least the minimum angle.
    camera_component_indices : IntegerArray
        Parallel rigid component of each camera, -1 for none, (N,): cameras
        whose relative positions the measurements fix, each with its own gauge.
    is_rigidity_checked : bool
        Whether the components are the parallel rigid components; above the
        size limit of the analysis each rigid body found by local rules is a
        component of its own, which may split rigid groups but never joins
        flexible ones.
    observation_residual_angles : Float64Array
        Angle in radians between each observation's ray and its point seen from
        its camera, (O,); NaN where either is not positioned.
    observation_scales : Float64Array
        Scale of each observation in the solve, in the frame of the result,
        (O,); NaN for observations the solve left out.
    direction_residual_angles : Float64Array
        Angle in radians between each relative direction and the difference of
        its centers, (D,); NaN where a center is not positioned, and empty
        without directions.
    direction_scales : Float64Array
        Scale of each relative direction in the solve, in the frame of the
        result, (D,); NaN for directions the solve left out.
    cost : float
        Final cost of the solver.
    iterations : int
        Solver steps taken.
    is_converged : bool
        Whether a tolerance or a vanishing trust region stopped the solver on the
        measurements left in the solve, rather than its iteration limit or an
        inexact linear solve; see the package README.
    """

    centers: Float64Array
    points: Float64Array
    is_camera_determined: BoolArray
    is_point_determined: BoolArray
    camera_component_indices: IntegerArray
    is_rigidity_checked: bool
    observation_residual_angles: Float64Array
    observation_scales: Float64Array
    direction_residual_angles: Float64Array
    direction_scales: Float64Array
    cost: float
    iterations: int
    is_converged: bool
