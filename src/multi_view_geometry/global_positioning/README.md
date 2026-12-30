# global_positioning

## Overview

Camera centers and points from rotated rays, without relative scales: GLOMAP's joint positioning of cameras and points (Pan et al., 2024), translation averaging of relative directions followed by triangulation, or both, with the residuals of BATA (Zhuang et al., 2018) or LUD (Özyeşil and Singer, 2015).

Directions between cameras can be filtered before positioning, which the positioner does not do itself. Its default settings ignore them, so choose measurements that include the cameras:

```python
from multi_view_geometry import (
    DirectionResidual,
    GlobalPositioner,
    GlobalPositioningParameters,
    PositioningMeasurements,
)
from multi_view_geometry.global_positioning import DirectionOutlierFilter

kept = directions.subset(DirectionOutlierFilter().inlier_mask(directions))
parameters = GlobalPositioningParameters.defaults(
    PositioningMeasurements.POINTS_AND_CAMERAS, DirectionResidual.BATA
)
positions = GlobalPositioner(parameters).position(observations, kept)
```

A result is converged when a tolerance, or a trust region so small that rounding leaves no step that lowers the cost, stopped the solver on the measurements left in the solve, rather than its iteration limit or an inexact linear solve. With outlier rays and without rejection this rarely happens within GLOMAP's 100 steps, since points keep sliding away; with rejection the solve may still stop at the limit while the cost creeps along a flat valley, and the result is then as usable as GLOMAP's.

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
| [result.py](result.py) | `GlobalPositions`: centers, points, which of them are determined, components, residual angles, scales, and convergence |
| [direction_graph.py](direction_graph.py) | `DirectionGraph`: unit directions between nodes, some of them eliminated in each solve, with their incidence |
| [initialization_method.py](initialization_method.py) | `PositionInitializationMethod`: linear or random start, with their trade-offs |
| [position_initializer.py](position_initializer.py) | `PositionInitializer`: interface of the starts |
| [position_initializers/](position_initializers/README.md) | The starts |
| [solver/](solver/README.md) | The robust Levenberg-Marquardt solve of positions and scales: the residuals, the reduced systems, steps, rejection of inconsistent rays, and the solution |
| [analysis/](analysis/README.md) | What a solution determines: the spread of the directions at each node, the parallel rigid components, and the gauge of each component |
| [filtering/](filtering/README.md) | Rejection of inconsistent relative directions before positioning |
