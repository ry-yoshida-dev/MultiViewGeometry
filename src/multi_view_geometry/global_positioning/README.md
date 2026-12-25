# global_positioning

## Overview

Camera centers and points from rotated rays, without relative scales: GLOMAP's joint positioning of cameras and points (Pan et al., 2024), translation averaging of relative directions followed by triangulation, or both, with the residuals of BATA (Zhuang et al., 2018) or LUD (Özyeşil and Singer, 2015).

Directions between cameras can be filtered before positioning, which the positioner does not do itself:

```python
from multi_view_geometry import GlobalPositioner
from multi_view_geometry.global_positioning import DirectionOutlierFilter

kept = directions.subset(DirectionOutlierFilter().inlier_mask(directions))
positions = GlobalPositioner().position(observations, kept)
```

A result is converged when a tolerance stopped the solver on the measurements left in the solve, rather than its iteration limit, a vanishing trust region, or an inexact linear solve. With outlier rays and without rejection this rarely happens within GLOMAP's 100 steps, since points keep sliding away; with rejection the solve may still stop at the limit while the cost creeps along a flat valley, and the result is then as usable as GLOMAP's.

## Components

| Component | Description |
|---|---|
| [global_positioner.py](global_positioner.py) | `GlobalPositioner`: constraints, start, solve, triangulation of the points left out, and the result |
| [parameters.py](parameters.py) | `GlobalPositioningParameters`: constraints, residual, kernel, start, iteration limits, thresholds, and solver, with the sources of their defaults and the published settings per choice |
| [positioning_measurements.py](positioning_measurements.py) | `PositioningMeasurements`: points, cameras, or both, with their trade-offs |
| [constraint_builder.py](constraint_builder.py) | `ConstraintBuilder`: interface of the measurement selections |
| [constraint_builders/](constraint_builders/README.md) | The selections |
| [constraint_graph.py](constraint_graph.py) | `ConstraintGraph`: the direction graph with where each observation, point, and direction went |
| [observation_rays.py](observation_rays.py) | `ObservationRays`: world-frame rays from cameras to points |
| [relative_directions.py](relative_directions.py) | `RelativeDirections`: world-frame directions between camera centers |
| [direction_outlier_filter.py](direction_outlier_filter.py) | `DirectionOutlierFilter`: 1DSfM's rejection of inconsistent directions by random 1D projections |
| [direction_ordering.py](direction_ordering.py) | `DirectionOrdering`: greedy or least absolute deviations order along each axis, with their measured trade-offs |
| [result.py](result.py) | `GlobalPositions`: centers, points, which of them are determined, components, residual angles, scales, and convergence |
| [direction_graph.py](direction_graph.py) | `DirectionGraph`: unit directions between nodes, some of them eliminated in each solve, with their incidence |
| [direction_residual.py](direction_residual.py) | `DirectionResidual`: choice of the BATA or LUD residual |
| [direction_residual_function.py](direction_residual_function.py) | `DirectionResidualFunction`: interface of the residual forms |
| [direction_residual_functions/](direction_residual_functions/README.md) | The BATA and LUD residuals |
| [measurement_rejection.py](measurement_rejection.py) | `MeasurementRejection`: rays to points that leave the solve while inconsistent, so that points cannot escape along outliers |
| [direction_solver.py](direction_solver.py) | `DirectionSolver`: robust Levenberg-Marquardt over positions and scales |
| [direction_step.py](direction_step.py) | `DirectionStep`: one clipped step with its predicted decrease and the projected gradient |
| [direction_solution.py](direction_solution.py) | `DirectionSolution`: positions, scales, cost, and convergence |
| [block_laplacian.py](block_laplacian.py) | `BlockLaplacian`: solves with a Laplacian of 3x3 blocks, the eliminated nodes removed first |
| [schur_pattern.py](schur_pattern.py) | `SchurPattern`: sparsity of the reduced system, computed once per graph |
| [initialization_method.py](initialization_method.py) | `PositionInitializationMethod`: linear or random start, with their trade-offs |
| [position_initializer.py](position_initializer.py) | `PositionInitializer`: interface of the starts |
| [position_initializers/](position_initializers/README.md) | The starts |
| [direction_spread.py](direction_spread.py) | `DirectionSpread`: angular spread of the directions at each node |
| [positions_assembler.py](positions_assembler.py) | `PositionsAssembler`: determination, components, and gauge of a solution |
| [parallel_rigidity.py](parallel_rigidity.py) | `ParallelRigidity`: parallel rigid components of a solution, by local rules and then a pivoted Cholesky factorization of what they leave apart |
| [rigid_components.py](rigid_components.py) | `RigidComponents`: the component of each kept node, and whether the analysis was exact |
| [rigid_body_finder.py](rigid_body_finder.py) | `RigidBodyFinder`: rigid bodies by rules of at most four nodes: triangles, non-coplanar quadrilaterals, nodes fixed by two body nodes, bodies sharing two nodes |
| [rigid_bodies.py](rigid_bodies.py) | `RigidBodies`: nodes of each body, and the directions they cover |
| [body_growth.py](body_growth.py) | `BodyGrowth`: growth of one body by the nodes two of its nodes fix |
| [body_registry.py](body_registry.py) | `BodyRegistry`: bodies found so far, merged by union-find |
| [body_constraints.py](body_constraints.py) | `BodyConstraints`: the directions between bodies, in the bodies' translations and scales, with free points eliminated |
| [position_gauge.py](position_gauge.py) | `PositionGauge`: centroid and scale fixed per component |
