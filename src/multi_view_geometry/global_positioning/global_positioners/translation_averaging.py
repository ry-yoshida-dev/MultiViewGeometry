from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import numpy as np

from ...triangulation import RayTriangulator
from ...view_rays import ViewRays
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
class TranslationAveragingGlobalPositioner(GlobalPositioner):
    """
    Camera centers from relative directions alone, then points by triangulation.

    From the initializer's start the solver minimizes the robust direction
    residuals of the camera pairs; the points seen at least
    ``minimum_track_length`` times by positioned cameras are then triangulated
    from their rays.

    Parameters
    ----------
    solver : DirectionSolver
        The configured solver, whose residual selects BATA or LUD.
    initializer : PositionInitializer
        Start of the positions and scales.
    parameters : GlobalPositioningParameters
        Track filter, triangulation, and determination settings.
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
        if directions is None:
            raise ValueError(
                "Invalid input: translation averaging needs relative directions."
            )
        if (
            observations is not None
            and observations.camera_count != directions.camera_count
        ):
            raise ValueError("Invalid input: the camera counts of the inputs differ.")
        parameters = self.parameters
        camera_count = directions.camera_count
        graph = DirectionGraph(
            kept_count=camera_count,
            node_count=camera_count,
            sources=directions.pairs[:, 0],
            targets=directions.pairs[:, 1],
            directions=directions.directions,
            weights=directions.direction_weights,
        )
        start, scales = self.initializer.initialize(
            graph, self.solver.residual, self.solver.scale_lower_bound
        )
        solution = self.solver.solve(graph, start, scales)
        centers = solution.positions
        camera_components = graph.edges.component_indices
        assembler = PositionsAssembler(parameters.minimum_spread_angle)
        if observations is None:
            empty = np.zeros(0, dtype=np.int64)
            return assembler.assemble(
                centers,
                np.zeros((0, 3)),
                assembler.camera_determination(graph, centers),
                np.zeros(0, dtype=np.bool_),
                camera_components,
                empty,
                solution,
            )
        is_positioned = np.all(np.isfinite(centers), axis=1)
        is_seen = is_positioned[observations.camera_indices]
        lengths = np.bincount(
            observations.point_indices[is_seen], minlength=observations.point_count
        )
        is_used = (
            is_seen
            & (lengths >= parameters.minimum_track_length)[observations.point_indices]
        )
        triangulated = RayTriangulator(
            method=parameters.triangulation_method
        ).triangulate(
            ViewRays(
                centers[observations.camera_indices[is_used]],
                observations.rays[is_used],
            ),
            observations.point_indices[is_used],
            observations.point_count,
        )
        is_triangulated = lengths >= parameters.minimum_track_length
        points = np.where(is_triangulated[:, np.newaxis], triangulated.points, np.nan)
        is_point_determined = triangulated.is_valid & assembler.point_determination(
            observations, centers, points, is_used
        )
        return assembler.assemble(
            centers,
            points,
            assembler.camera_determination(graph, centers),
            is_point_determined,
            camera_components,
            PositionsAssembler.point_components(
                observations, camera_components, is_used
            ),
            solution,
        )
