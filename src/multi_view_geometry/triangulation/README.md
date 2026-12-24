# triangulation

## Overview

Points from the rays of several views: one point robustly by sample consensus, or many points at once by least squares.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `TriangulationSolver`: one point from rays with outliers |
| [residual_calculator.py](residual_calculator.py) | `TriangulationResidualCalculator`: angle between each ray and the direction to the point |
| [ray_triangulator.py](ray_triangulator.py) | `RayTriangulator`: vectorized least-squares intersection of many points |
| [triangulated_points.py](triangulated_points.py) | `TriangulatedPoints`: points, triangulation angles, and validity |
