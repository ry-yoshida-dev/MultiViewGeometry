# global_positioning

## Overview

Camera centers and points from rotated rays, without relative scales: GLOMAP's joint positioning of cameras and points (Pan et al., 2024), or translation averaging of relative directions by BATA (Zhuang et al., 2018) or LUD (Özyeşil and Singer, 2015) followed by triangulation.

## Components

| Component | Description |
|---|---|
| [method.py](method.py) | `GlobalPositioningMethod`: joint, BATA, or LUD, with their residuals, default kernels, and trade-offs |
| [parameters.py](parameters.py) | `GlobalPositioningParameters`: start, kernel, iteration limits, track and spread thresholds, and solvers, with the sources of their defaults |
| [global_positioner.py](global_positioner.py) | `GlobalPositioner`: interface of the methods |
| [global_positioners/](global_positioners/README.md) | The methods |
| [observation_rays.py](observation_rays.py) | `ObservationRays`: world-frame rays from cameras to points |
| [relative_directions.py](relative_directions.py) | `RelativeDirections`: world-frame directions between camera centers |
| [result.py](result.py) | `GlobalPositions`: centers, points, which of them are determined, components, and convergence |
| [direction_graph.py](direction_graph.py) | `DirectionGraph`: unit directions between nodes, some of them eliminated in each solve |
| [direction_residual.py](direction_residual.py) | `DirectionResidual`: the BATA and LUD forms of a direction residual |
| [direction_solver.py](direction_solver.py) | `DirectionSolver`: robust Levenberg-Marquardt over positions and scales |
| [direction_solution.py](direction_solution.py) | `DirectionSolution`: positions, scales, cost, and convergence |
| [block_laplacian.py](block_laplacian.py) | `BlockLaplacian`: solves with a Laplacian of 3x3 blocks, the eliminated nodes removed first |
| [schur_pattern.py](schur_pattern.py) | `SchurPattern`: sparsity of the reduced system, computed once per graph |
| [initialization_method.py](initialization_method.py) | `PositionInitializationMethod`: linear or random start, with their trade-offs |
| [position_initializer.py](position_initializer.py) | `PositionInitializer`: interface of the starts |
| [position_initializers/](position_initializers/README.md) | The starts |
| [direction_spread.py](direction_spread.py) | `DirectionSpread`: angular spread of the directions at each node |
| [positions_assembler.py](positions_assembler.py) | `PositionsAssembler`: determination, components, and gauge of a solution |
| [position_gauge.py](position_gauge.py) | `PositionGauge`: centroid and scale fixed per component |
