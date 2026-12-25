from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..triangulation import RayTriangulator
from ..view_rays import ViewRays
from .constraint_graph import ConstraintGraph
from .direction_solution import DirectionSolution
from .direction_solver import DirectionSolver
from .observation_rays import ObservationRays
from .parameters import GlobalPositioningParameters
from .positions_assembler import PositionsAssembler
from .relative_directions import RelativeDirections
from .result import GlobalPositions


@dataclass(frozen=True)
class GlobalPositioner:
    """
    Camera centers and points from directions, given the camera rotations.

    The constraint builder selects the measurements: rays toward points,
    relative directions between cameras, or both. From the initializer's start
    the direction solver minimizes their robust residuals over the positions,
    eliminating the points in each step; points the solve leaves out are
    triangulated from their rays when at least ``minimum_track_length``
    positioned cameras see them.

    Parameters
    ----------
    parameters : GlobalPositioningParameters, default GlobalPositioningParameters()
        Settings of the positioning; the default is GLOMAP's joint positioning
        of cameras and points.
    """

    parameters: GlobalPositioningParameters = field(
        default_factory=GlobalPositioningParameters
    )

    @property
    def solver(self) -> DirectionSolver:
        """Return the configured direction solver."""
        parameters = self.parameters
        return DirectionSolver(
            residual=parameters.residual.build(),
            kernel=parameters.kernel,
            scale_lower_bound=parameters.scale_lower_bound,
            max_iterations=parameters.max_iterations,
            function_tolerance=parameters.function_tolerance,
            linear_solver=parameters.linear_solver,
        )

    def position(
        self,
        observations: ObservationRays,
        directions: RelativeDirections | None = None,
    ) -> GlobalPositions:
        """
        Position the cameras and points.

        Parameters
        ----------
        observations : ObservationRays
            World-frame rays from the cameras toward the points; may be empty.
        directions : RelativeDirections, optional
            World-frame directions between camera centers, required when the
            constraints use them.

        Returns
        -------
        GlobalPositions
            Centers and points, each component in its own similarity gauge.

        Raises
        ------
        ValueError
            If the constraints need directions that are missing, or the camera
            counts of the inputs differ.
        """
        if directions is not None and directions.camera_count != (
            observations.camera_count
        ):
            raise ValueError("Invalid input: the camera counts of the inputs differ.")
        parameters = self.parameters
        constraints = parameters.constraints.build(
            observations, directions, parameters.minimum_track_length
        )
        graph = constraints.graph
        solver = self.solver
        start, scales = parameters.initializer.initialize(
            graph, solver.residual, solver.scale_lower_bound
        )
        solution = solver.solve(graph, start, scales)
        camera_count = observations.camera_count
        centers = solution.positions[:camera_count]
        components = graph.edges.component_indices
        camera_components = components[:camera_count]
        is_solved_point = constraints.point_nodes >= 0
        points = np.full((observations.point_count, 3), np.nan)
        points[is_solved_point] = solution.positions[
            constraints.point_nodes[is_solved_point]
        ]
        point_components = np.full(observations.point_count, -1, dtype=np.int64)
        point_components[is_solved_point] = components[
            constraints.point_nodes[is_solved_point]
        ]
        is_positioned = np.all(np.isfinite(centers), axis=1)
        is_triangulable = self._triangulable(
            observations, is_positioned, ~is_solved_point
        )
        is_used = (constraints.observation_edges >= 0) | is_triangulable[
            observations.point_indices
        ] & is_positioned[observations.camera_indices]
        assembler = PositionsAssembler(parameters.minimum_spread_angle)
        is_triangulated_valid = np.ones(observations.point_count, dtype=np.bool_)
        if np.any(is_triangulable):
            is_seen = is_used & is_triangulable[observations.point_indices]
            triangulated = RayTriangulator(
                method=parameters.triangulation_method
            ).triangulate(
                ViewRays(
                    centers[observations.camera_indices[is_seen]],
                    observations.rays[is_seen],
                ),
                observations.point_indices[is_seen],
                observations.point_count,
            )
            points[is_triangulable] = triangulated.points[is_triangulable]
            is_triangulated_valid = ~is_triangulable | triangulated.is_valid
            point_components = np.where(
                is_triangulable,
                PositionsAssembler.point_components(
                    observations, camera_components, is_seen
                ),
                point_components,
            )
        is_point_determined = is_triangulated_valid & assembler.point_determination(
            observations, centers, points, is_used
        )
        return self._assembled(
            assembler,
            constraints,
            solution,
            centers,
            points,
            is_point_determined,
            camera_components,
            point_components,
        )

    def _triangulable(
        self,
        observations: ObservationRays,
        is_positioned: BoolArray,
        is_candidate: BoolArray,
    ) -> BoolArray:
        # Points left out of the solve that enough positioned cameras see.
        is_seen = is_positioned[observations.camera_indices]
        lengths = np.bincount(
            observations.point_indices[is_seen], minlength=observations.point_count
        )
        return is_candidate & (lengths >= self.parameters.minimum_track_length)

    def _assembled(
        self,
        assembler: PositionsAssembler,
        constraints: ConstraintGraph,
        solution: DirectionSolution,
        centers: Float64Array,
        points: Float64Array,
        is_point_determined: BoolArray,
        camera_components: IntegerArray,
        point_components: IntegerArray,
    ) -> GlobalPositions:
        gauged_centers, gauged_points = assembler.gauge(
            centers, points, camera_components, point_components
        )
        return GlobalPositions(
            centers=gauged_centers,
            points=gauged_points,
            is_camera_determined=assembler.camera_determination(
                constraints.graph, centers
            ),
            is_point_determined=is_point_determined,
            camera_component_indices=camera_components,
            cost=solution.cost,
            iterations=solution.iterations,
            is_converged=solution.is_converged,
        )
