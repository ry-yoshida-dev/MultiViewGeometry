from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import IntegerArray

from ..constraint_builder import ConstraintBuilder
from ..constraint_graph import ConstraintGraph
from ..direction_graph import DirectionGraph
from ..observation_rays import ObservationRays
from ..relative_directions import RelativeDirections


@dataclass(frozen=True)
class PointConstraintBuilder(ConstraintBuilder):
    """
    The rays from the cameras toward the points, GLOMAP's ``ONLY_POINTS``.

    Every observation of a point seen at least the minimum number of times is
    a measurement from its camera toward the point; relative directions are
    ignored. Points tie every camera to many others, so cameras on a line, pure
    forward motion, and pairs with tiny baselines are still positioned, and
    wrong relative translations cannot mislead the solve.
    """

    @property
    @override
    def is_directions_required(self) -> bool:
        return False

    @override
    def build(
        self,
        observations: ObservationRays,
        directions: RelativeDirections | None,
        minimum_track_length: int,
    ) -> ConstraintGraph:
        graph, point_nodes, observation_edges = PointConstraintBuilder.point_graph(
            observations, minimum_track_length
        )
        direction_count = 0 if directions is None else directions.count
        return ConstraintGraph(
            graph,
            point_nodes,
            observation_edges,
            np.full(direction_count, -1, dtype=np.int64),
        )

    @staticmethod
    def point_graph(
        observations: ObservationRays, minimum_track_length: int
    ) -> tuple[DirectionGraph, IntegerArray, IntegerArray]:
        """
        Return the graph of the point rays, the node of each point, and the edge of each observation.

        Parameters
        ----------
        observations : ObservationRays
            The observations.
        minimum_track_length : int
            Fewest observations of a point for its rays to take part.
        """
        camera_count = observations.camera_count
        is_used_point = observations.track_lengths >= minimum_track_length
        is_used = is_used_point[observations.point_indices]
        used_points = np.flatnonzero(is_used_point)
        point_nodes = np.full(observations.point_count, -1, dtype=np.int64)
        point_nodes[used_points] = camera_count + np.arange(len(used_points))
        observation_edges = np.full(observations.count, -1, dtype=np.int64)
        observation_edges[is_used] = np.arange(int(np.count_nonzero(is_used)))
        graph = DirectionGraph(
            kept_count=camera_count,
            node_count=camera_count + len(used_points),
            sources=observations.camera_indices[is_used],
            targets=point_nodes[observations.point_indices[is_used]],
            directions=observations.rays[is_used],
            weights=observations.observation_weights[is_used],
        )
        return (graph, point_nodes, observation_edges)
