from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ..constraint_builder import ConstraintBuilder
from ..constraint_graph import ConstraintGraph
from ..direction_graph import DirectionGraph
from ..observation_rays import ObservationRays
from ..relative_directions import RelativeDirections


@dataclass(frozen=True)
class CameraConstraintBuilder(ConstraintBuilder):
    """
    The relative directions between the cameras: translation averaging, GLOMAP's ``ONLY_CAMERAS``.

    Only the camera graph enters, so it is fast, but every camera's directions
    must spread over more than a line, and the relative translations of
    two-view geometry are trusted; the points are triangulated afterwards.
    """

    @property
    @override
    def is_directions_required(self) -> bool:
        return True

    @override
    def build(
        self,
        observations: ObservationRays,
        directions: RelativeDirections | None,
        minimum_track_length: int,
    ) -> ConstraintGraph:
        if directions is None:
            raise ValueError(
                "Invalid input: positioning from cameras needs relative directions."
            )
        camera_count = directions.camera_count
        graph = DirectionGraph(
            kept_count=camera_count,
            node_count=camera_count,
            sources=directions.pairs[:, 0],
            targets=directions.pairs[:, 1],
            directions=directions.directions,
            weights=directions.direction_weights,
        )
        return ConstraintGraph(
            graph,
            np.full(observations.point_count, -1, dtype=np.int64),
            np.full(observations.count, -1, dtype=np.int64),
            np.arange(directions.count),
        )
