# multi_view_geometry

## Overview

Ray-based geometry of calibrated cameras: input data, poses, the shared weighted refinement, and the solvers grouped by problem.

## Components

| Component | Description |
|---|---|
| [relative_pose/](relative_pose/README.md) | Relative pose of two cameras from ray pairs |
| [absolute_pose/](absolute_pose/README.md) | Camera pose from rays to known points |
| [triangulation/](triangulation/README.md) | Points from rays of several views |
| [pose.py](pose.py) | `Pose`: rigid transform with its rotation, translation, center, and inverse |
| [pose_parameters.py](pose_parameters.py) | `PoseParameters`: poses as flat parameter rows for the solvers |
| [ray_pairs.py](ray_pairs.py) | `RayPairs`: corresponding rays of two cameras |
| [point_rays.py](point_rays.py) | `PointRays`: camera rays toward known points |
| [view_rays.py](view_rays.py) | `ViewRays`: world rays from camera centers |
| [directions.py](directions.py) | `Directions`: validation of 3D vectors and scaling to unit length |
| [weighted_refinement.py](weighted_refinement.py) | `WeightedRefinement`: starting models and Levenberg-Marquardt for weighted rows |
| [refinable_model.py](refinable_model.py) | `RefinableModel`: what a solver provides to the weighted refinement |
| [ray_depths.py](ray_depths.py) | `RayDepths`: depths of the closest points of two rays |
| [ray_angles.py](ray_angles.py) | `RayAngles`: angles and smooth differences between rays |
| [linear_algebra.py](linear_algebra.py) | `LinearAlgebra`: batched decompositions with float64 result types |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
