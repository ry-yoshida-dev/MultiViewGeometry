from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..triangulation import TriangulationAngles
from .direction_graph import DirectionGraph
from .direction_solution import DirectionSolution
from .direction_spread import DirectionSpread
from .observation_rays import ObservationRays
from .position_gauge import PositionGauge
from .result import GlobalPositions


@dataclass(frozen=True)
class PositionsAssembler:
    """
    Determination flags and the gauge of solved positions, shared by the positioners.

    Parameters
    ----------
    minimum_spread_angle : float
        Smallest spread in radians of the directions at a camera, and smallest
        triangulation angle of a point, for it to count as determined.
    """

    minimum_spread_angle: float

    def camera_determination(
        self, graph: DirectionGraph, centers: Float64Array
    ) -> BoolArray:
        """
        Return whether each of the K kept cameras is positioned and its directions spread.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements, with the cameras as kept nodes.
        centers : Float64Array
            Solved centers with shape (K, 3).
        """
        nodes, directions = graph.node_directions()
        spreads = DirectionSpread.angles(nodes, directions, graph.node_count)
        is_positioned = np.all(np.isfinite(centers), axis=1)
        return is_positioned & (
            spreads[: graph.kept_count] >= self.minimum_spread_angle
        )

    def point_determination(
        self,
        observations: ObservationRays,
        centers: Float64Array,
        points: Float64Array,
        is_used: BoolArray,
    ) -> BoolArray:
        """
        Return whether each point is positioned and seen under the minimum triangulation angle.

        Parameters
        ----------
        observations : ObservationRays
            The observations.
        centers : Float64Array
            Camera centers with shape (N, 3).
        points : Float64Array
            Points with shape (P, 3).
        is_used : BoolArray
            Whether each observation took part, (O,).
        """
        cameras = observations.camera_indices[is_used]
        indices = observations.point_indices[is_used]
        offsets = points[indices] - centers[cameras]
        is_finite = np.all(np.isfinite(offsets), axis=1) & np.any(
            np.not_equal(offsets, 0.0), axis=1
        )
        angles = TriangulationAngles.largest(
            offsets[is_finite], indices[is_finite], observations.point_count
        )
        return np.all(np.isfinite(points), axis=1) & (
            angles >= self.minimum_spread_angle
        )

    @staticmethod
    def point_components(
        observations: ObservationRays,
        camera_components: IntegerArray,
        is_used: BoolArray,
    ) -> IntegerArray:
        """Return the component of each point's first used observation, -1 for none, (P,)."""
        components = np.full(observations.point_count, -1, dtype=np.int64)
        cameras = observations.camera_indices[is_used][::-1]
        indices = observations.point_indices[is_used][::-1]
        components[indices] = camera_components[cameras]
        return components

    def assemble(
        self,
        centers: Float64Array,
        points: Float64Array,
        is_camera_determined: BoolArray,
        is_point_determined: BoolArray,
        camera_components: IntegerArray,
        point_components: IntegerArray,
        solution: DirectionSolution,
    ) -> GlobalPositions:
        """Return the positions in the gauge of their positioned cameras."""
        gauged_centers, gauged_points = PositionGauge.normalized(
            centers,
            points,
            camera_components,
            point_components,
            np.all(np.isfinite(centers), axis=1),
        )
        return GlobalPositions(
            centers=gauged_centers,
            points=gauged_points,
            is_camera_determined=is_camera_determined,
            is_point_determined=is_point_determined,
            camera_component_indices=camera_components,
            cost=solution.cost,
            iterations=solution.iterations,
            is_converged=solution.is_converged,
        )
