from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np

from ..constraint_builder import ConstraintBuilder
from ..constraint_graph import ConstraintGraph
from ..direction_graph import DirectionGraph
from ..observation_rays import ObservationRays
from ..relative_directions import RelativeDirections
from .points import PointConstraintBuilder


@dataclass(frozen=True)
class PointAndCameraConstraintBuilder(ConstraintBuilder):
    """
    The point rays and the relative directions together, GLOMAP's ``POINTS_AND_CAMERAS``.

    Balanced, the weight of every point ray is multiplied by ``balance`` times
    the number of relative directions over the number of points that take part,
    GLOMAP's ``POINTS_AND_CAMERAS_BALANCED`` with ``constraint_reweight_scale``
    (glomap/estimators/global_positioning.cc), so that the points do not drown
    the camera graph.

    Parameters
    ----------
    is_balanced : bool, default True
        Whether the point rays are reweighted against the directions.
    balance : float, default 1.0
        Multiplier of the balanced weights. GLOMAP's
        ``constraint_reweight_scale``.

    Raises
    ------
    ValueError
        If the balance is not positive and finite.
    """

    is_balanced: bool = True
    balance: float = 1.0

    def __post_init__(self) -> None:
        """Validate the balance."""
        if not (math.isfinite(self.balance) and self.balance > 0.0):
            raise ValueError(
                f"Invalid balance: must be positive and finite, got {self.balance}."
            )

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
                "Invalid input: positioning from points and cameras needs relative directions."
            )
        points, point_nodes, observation_edges = PointConstraintBuilder.point_graph(
            observations, minimum_track_length
        )
        point_count = points.node_count - points.kept_count
        factor = (
            self.balance * directions.count / point_count
            if self.is_balanced and directions.count > 0 and point_count > 0
            else 1.0
        )
        graph = DirectionGraph(
            kept_count=points.kept_count,
            node_count=points.node_count,
            sources=np.concatenate([directions.pairs[:, 0], points.sources]),
            targets=np.concatenate([directions.pairs[:, 1], points.targets]),
            directions=np.concatenate([directions.directions, points.directions]),
            weights=np.concatenate(
                [directions.direction_weights, factor * points.weights]
            ),
        )
        is_used = observation_edges >= 0
        observation_edges[is_used] += directions.count
        return ConstraintGraph(
            graph, point_nodes, observation_edges, np.arange(directions.count)
        )
