from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..ray_angles import RayAngles
from ..triangulation import RayTriangulator
from ..view_rays import ViewRays
from .analysis.positions_assembler import PositionsAssembler
from .analysis.rigid_components import RigidComponents
from .constraint_graph import ConstraintGraph
from .observation_rays import ObservationRays
from .parameters import GlobalPositioningParameters
from .relative_directions import RelativeDirections
from .result import GlobalPositions
from .solver.direction_solution import DirectionSolution
from .solver.direction_solver import DirectionSolver


@dataclass(frozen=True)
class GlobalPositioner:
    """
    Camera centers and points from directions, given the camera rotations.

    The constraint builder selects the measurements: rays toward points,
    relative directions between cameras, or both. From the initializer's start
    the direction solver minimizes their robust residuals over the positions,
    eliminating the points in each step; points the solve leaves out are
    triangulated from their rays when at least ``minimum_track_length``
    positioned cameras see them. The parallel rigid components of the solution
    are its gauge components: cameras that the directions do not tie together
    are not related, and a camera alone in its component is not determined.
    A point belongs to the component of its first camera.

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
            gradient_tolerance=parameters.gradient_tolerance,
            is_scale_projected=parameters.is_scale_projected,
            linear_solver=parameters.linear_solver,
            rejection=parameters.rejection,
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
        component_finder = parameters.rigidity
        rigid_components = component_finder.components(
            graph, solution.positions, parameters.minimum_spread_angle
        )
        camera_components = rigid_components.labels
        points = np.full((observations.point_count, 3), np.nan)
        is_in_solve = constraints.point_nodes >= 0
        points[is_in_solve] = solution.positions[constraints.point_nodes[is_in_solve]]
        is_solved_point = np.all(np.isfinite(points), axis=1)
        is_positioned = np.all(np.isfinite(centers), axis=1)
        is_triangulable = self._triangulable(
            observations, is_positioned, ~is_solved_point
        )
        observation_edges = constraints.observation_edges
        is_in_solve_edge = observation_edges >= 0
        is_used = np.zeros(observations.count, dtype=np.bool_)
        is_used[is_in_solve_edge] = solution.is_used[
            observation_edges[is_in_solve_edge]
        ]
        is_used |= (
            is_triangulable[observations.point_indices]
            & is_positioned[observations.camera_indices]
        )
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
        point_components = PositionsAssembler.point_components(
            observations, camera_components, is_used
        )
        is_point_determined = is_triangulated_valid & assembler.point_determination(
            observations, centers, points, is_used
        )
        return self._assembled(
            assembler,
            constraints,
            solution,
            observations,
            directions,
            centers,
            points,
            is_point_determined,
            rigid_components,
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
        observations: ObservationRays,
        directions: RelativeDirections | None,
        centers: Float64Array,
        points: Float64Array,
        is_point_determined: BoolArray,
        rigid_components: RigidComponents,
        point_components: IntegerArray,
    ) -> GlobalPositions:
        camera_components = rigid_components.labels
        gauged_centers, gauged_points, factors = assembler.gauge(
            centers, points, camera_components, point_components
        )
        graph = constraints.graph
        residual = self.parameters.residual.build()
        edge_components = camera_components[graph.sources]
        edge_factors = np.ones(graph.count)
        has_factor = edge_components >= 0
        edge_factors[has_factor] = factors[edge_components[has_factor]]
        edge_scales = np.where(
            solution.is_used, residual.rescaled(solution.scales, edge_factors), np.nan
        )
        observation_angles = self._angles(
            observations.rays,
            gauged_points[observations.point_indices]
            - gauged_centers[observations.camera_indices],
        )
        if directions is None:
            direction_angles = np.zeros(0)
        else:
            direction_pairs = directions.pairs
            direction_angles = self._angles(
                directions.directions,
                gauged_centers[direction_pairs[:, 1]]
                - gauged_centers[direction_pairs[:, 0]],
            )
        return GlobalPositions(
            centers=gauged_centers,
            points=gauged_points,
            is_camera_determined=assembler.camera_determination(graph, centers)
            & self._is_in_group(camera_components),
            is_point_determined=is_point_determined,
            camera_component_indices=camera_components,
            is_rigidity_checked=rigid_components.is_exact,
            observation_residual_angles=observation_angles,
            observation_scales=self._edge_values(
                edge_scales, constraints.observation_edges
            ),
            direction_residual_angles=direction_angles,
            direction_scales=self._edge_values(
                edge_scales, constraints.direction_edges
            ),
            cost=solution.cost,
            iterations=solution.iterations,
            is_converged=solution.is_converged,
        )

    @staticmethod
    def _is_in_group(components: IntegerArray) -> BoolArray:
        # Whether each camera shares its rigid component with another.
        sizes = np.bincount(components[components >= 0], minlength=1)
        return (components >= 0) & (sizes[np.maximum(components, 0)] >= 2)

    @staticmethod
    def _angles(rays: Float64Array, offsets: Float64Array) -> Float64Array:
        # NaN where an end is not positioned.
        angles = RayAngles.between(rays, offsets)
        return np.where(np.all(np.isfinite(offsets), axis=1), angles, np.nan)

    @staticmethod
    def _edge_values(values: Float64Array, edges: IntegerArray) -> Float64Array:
        result = np.full(len(edges), np.nan)
        is_used = edges >= 0
        result[is_used] = values[edges[is_used]]
        return result
