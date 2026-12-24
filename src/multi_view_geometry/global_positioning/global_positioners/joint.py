from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import numpy as np

from ..direction_graph import DirectionGraph
from ..direction_solver import DirectionSolver
from ..global_positioner import GlobalPositioner
from ..observation_rays import ObservationRays
from ..position_initializer import PositionInitializer
from ..positions_assembler import PositionsAssembler
from ..relative_directions import RelativeDirections
from ..result import GlobalPositions

if TYPE_CHECKING:
    from ..parameters import GlobalPositioningParameters


@dataclass(frozen=True)
class JointGlobalPositioner(GlobalPositioner):
    """
    Cameras and points together from the observation rays, as GLOMAP positions them.

    Every observation of a point seen at least ``minimum_track_length`` times is
    a measurement from its camera toward the point, with its own scale; from
    the initializer's start the solver minimizes the robust BATA residuals over
    all cameras and points, eliminating the points in each step.
    Relative directions are not used.

    Parameters
    ----------
    solver : DirectionSolver
        The configured solver.
    initializer : PositionInitializer
        Start of the positions and scales.
    parameters : GlobalPositioningParameters
        Track filter, and determination settings.
    """

    solver: DirectionSolver
    initializer: PositionInitializer
    parameters: GlobalPositioningParameters

    @override
    def position(
        self,
        observations: ObservationRays | None = None,
        directions: RelativeDirections | None = None,
    ) -> GlobalPositions:
        if observations is None:
            raise ValueError("Invalid input: the joint method needs observation rays.")
        if (
            directions is not None
            and directions.camera_count != observations.camera_count
        ):
            raise ValueError("Invalid input: the camera counts of the inputs differ.")
        parameters = self.parameters
        camera_count = observations.camera_count
        is_used_point = observations.track_lengths >= parameters.minimum_track_length
        is_used = is_used_point[observations.point_indices]
        used_points = np.flatnonzero(is_used_point)
        compact = np.full(observations.point_count, -1, dtype=np.int64)
        compact[used_points] = np.arange(len(used_points))
        node_count = camera_count + len(used_points)
        graph = DirectionGraph(
            kept_count=camera_count,
            node_count=node_count,
            sources=observations.camera_indices[is_used],
            targets=camera_count + compact[observations.point_indices[is_used]],
            directions=observations.rays[is_used],
            weights=observations.observation_weights[is_used],
        )
        start, scales = self.initializer.initialize(
            graph, self.solver.residual, self.solver.scale_lower_bound
        )
        solution = self.solver.solve(graph, start, scales)
        centers = solution.positions[:camera_count]
        points = np.full((observations.point_count, 3), np.nan)
        points[used_points] = solution.positions[camera_count:]
        assembler = PositionsAssembler(parameters.minimum_spread_angle)
        components = graph.edges.component_indices
        camera_components = components[:camera_count]
        point_components = np.full(observations.point_count, -1, dtype=np.int64)
        point_components[used_points] = components[camera_count:]
        return assembler.assemble(
            centers,
            points,
            assembler.camera_determination(graph, centers),
            assembler.point_determination(observations, centers, points, is_used),
            camera_components,
            point_components,
            solution,
        )
