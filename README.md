# MultiViewGeometry

## Overview

Minimal solvers for the geometry of calibrated cameras, built for [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus). They work on unit rays instead of normalized image coordinates, so any camera model works, including fisheye lenses that see more than a hemisphere: unproject pixels to rays first.

| Problem | Solver | Data | Sample | Models per sample | Residual calculator (radians) |
|---|---|---|---|---|---|
| Relative pose | `FivePointRelativePoseSolver` | `RayPairs` | 5 | up to 10 | `EpipolarResidualCalculator` |
| Relative pose | `EightPointRelativePoseSolver` | `RayPairs` | 8 | 1 | `EpipolarResidualCalculator` |
| Absolute pose | `P3PSolver` | `PointRays` | 3 | up to 4 | `ReprojectionAngleResidualCalculator` |
| Triangulation | `TriangulationSolver` | `ViewRays` | 2 | 1 | `TriangulationResidualCalculator` |

Residuals are angles, so divide a pixel threshold by the focal length. Each solver keeps only the poses that put the sample in front of the cameras. Its weighted refinement starts from the model of the previous round, when SampleConsensus passes one, or from well-spread minimal samples, and minimizes smooth angular residuals by Levenberg-Marquardt with analytic Jacobians; relative poses also start from the linear eight-point solution, so planar scenes work. `RayTriangulator` intersects the rays of many points at once, with triangulation angles and validity, and `TriangulationAngles` gives the angles of points already known.

Each choice of algorithm is one enum, with its trade-offs in the member docstrings:

| Enum | Members (default first) | Used by |
|---|---|---|
| `EpipolarDistance` | `ANGULAR` (exact rotation onto an epipolar plane), `SAMPSON` (first order) | `EpipolarResidualCalculator`, relative pose solvers |
| `P3PMethod` | `LAMBDA_TWIST` (Persson and Nordberg, 2018), `GRUNERT` (quartic by companion eigenvalues) | `P3PSolver` |
| `TriangulationMethod` | `OPTIMAL_ANGULAR` (Lee and Civera, 2019; Gauss-Newton for more rays), `INVERSE_DEPTH_WEIGHTED_MIDPOINT`, `MIDPOINT` | `TriangulationSolver`, `RayTriangulator` |
| `DerivativeMethod` | `ANALYTIC`, `CENTRAL_DIFFERENCE` (to verify a model's Jacobians) | `WeightedRefinement` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/MultiViewGeometry.git
```

## Usage

```python
import numpy as np
from sample_consensus import MagsacEvaluatorConfig, SACRunner

from multi_view_geometry import (
    EpipolarResidualCalculator,
    FivePointRelativePoseSolver,
    P3PSolver,
    PointRays,
    RayPairs,
    RayTriangulator,
    ReprojectionAngleResidualCalculator,
    ViewRays,
)

generator = np.random.default_rng(0)
points = generator.uniform([-5.0, -5.0, 5.0], [5.0, 5.0, 11.0], (200, 3))
second_center = np.array([1.0, 0.0, 0.0])
first_rays = points  # rays need not be unit length
second_rays = points - second_center  # the second camera is shifted, not rotated
second_rays[:50] = generator.normal(size=(50, 3))  # wrong matches
threshold = 1.0 / 500.0  # one pixel at a focal length of 500 pixels

relative = SACRunner(
    solver=FivePointRelativePoseSolver(),
    residual_calculator=EpipolarResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=threshold),
    seed=0,
).run(RayPairs(first_rays, second_rays))
print(
    relative.model.translation.round(3) + 0.0
)  # [-1.  0.  0.]: a direction, the scale is unknown
print(relative.inlier_count)  # 150

# Absolute pose of the second camera from its rays to the known points.
absolute = SACRunner(
    solver=P3PSolver(),
    residual_calculator=ReprojectionAngleResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=threshold),
    seed=0,
).run(PointRays(second_rays, points))
print(absolute.model.center.round(3) + 0.0)  # [1. 0. 0.]

# Triangulate the inliers from both cameras.
inliers = relative.inlier_indices
centers = np.repeat(np.array([[0.0, 0.0, 0.0], second_center]), len(inliers), axis=0)
directions = np.concatenate([first_rays[inliers], second_rays[inliers]])
triangulated = RayTriangulator().triangulate(
    ViewRays(centers, directions), np.tile(np.arange(len(inliers)), 2)
)
print(np.allclose(triangulated.points, points[inliers]))  # True
```
