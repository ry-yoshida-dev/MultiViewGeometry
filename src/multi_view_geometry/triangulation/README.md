# triangulation

## Overview

Points from the rays of several views: one point robustly by sample consensus, or many points at once by least squares.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `TriangulationSolver`: one point from rays with outliers |
| [residual_calculator.py](residual_calculator.py) | `TriangulationResidualCalculator`: angle between each ray and the direction to the point |
| [ray_triangulator.py](ray_triangulator.py) | `RayTriangulator`: vectorized intersection of many points by any method |
| [method.py](method.py) | `TriangulationMethod`: midpoint, inverse-depth-weighted midpoint, or optimal angular, with their trade-offs |
| [ray_pair_intersection.py](ray_pair_intersection.py) | `RayPairIntersection`: closed-form two-ray points for each method |
| [ray_groups.py](ray_groups.py) | `RayGroups`: rays grouped by validated point indices, with group sums and widest ray pairs |
| [angles.py](angles.py) | `TriangulationAngles`: largest angle between the rays of each point, without triangulating |
| [triangulated_points.py](triangulated_points.py) | `TriangulatedPoints`: points, triangulation angles, and validity |
