# multi_view_geometry

## Overview

Ray-based geometry of calibrated cameras: input data, poses, the shared weighted refinement, the solvers grouped by problem, the global rotation averaging and positioning of many cameras, and the calibration of their focal lengths from their pairs.

## Components

| Component | Description |
|---|---|
| [relative_pose/](relative_pose/README.md) | Relative pose of two cameras from ray pairs |
| [absolute_pose/](absolute_pose/README.md) | Camera pose from rays to known points |
| [homography/](homography/README.md) | Homographies of planar scenes and pure rotations, and their split into poses |
| [triangulation/](triangulation/README.md) | Points from rays of several views |
| [similarity/](similarity/README.md) | Similarity transforms between point sets, estimated in closed form, by maximum likelihood, or robustly |
| [rotation_averaging/](rotation_averaging/README.md) | Global rotations from relative rotations |
| [global_positioning/](global_positioning/README.md) | Camera centers and points from rotated rays and relative directions |
| [focal_calibration/](focal_calibration/README.md) | Focal lengths of many cameras from the fundamental matrices of their pairs |
| [refinement/](refinement/README.md) | Weighted Levenberg-Marquardt refinement shared by the solvers |
| [pose.py](pose.py) | `Pose`: rigid transform with its rotation, translation, center, and inverse |
| [pose_parameters.py](pose_parameters.py) | `PoseParameters`: poses as flat parameter rows for the solvers |
| [ray_pairs.py](ray_pairs.py) | `RayPairs`: corresponding rays of two cameras |
| [point_rays.py](point_rays.py) | `PointRays`: camera rays toward known points |
| [view_rays.py](view_rays.py) | `ViewRays`: world rays from camera centers |
| [direction_normalizer.py](direction_normalizer.py) | `DirectionNormalizer`: validation of 3D vectors and scaling to unit length |
| [ray_depths.py](ray_depths.py) | `RayDepths`: depths of the closest points of two rays |
| [ray_whitener.py](ray_whitener.py) | `RayWhitener`: whitening of rays, the conditioning of linear solvers on the sphere |
| [ray_angles.py](ray_angles.py) | `RayAngles`: angles in the chord form and smooth differences between rays |
| [linear_algebra.py](linear_algebra.py) | `LinearAlgebra`: batched small-matrix kernels, closed-form products, tangent bases, and solves with float64 result types |
| [robust/](robust/README.md) | Robust kernels of squared residual norms with their weights |
| [least_absolute_deviations/](least_absolute_deviations/README.md) | Least absolute deviations by ADMM or reweighted least squares |
| [linear_systems/](linear_systems/README.md) | Dense, sparse, and iterative solvers of sparse positive definite systems |
| [graph_edges.py](graph_edges.py) | `GraphEdges`: validated node pairs with cached degrees, connected components, and adjacency |
| [measurement_index_validator.py](measurement_index_validator.py) | `MeasurementIndexValidator`: validation of the node indices of measurements |
| [measurement_weight_validator.py](measurement_weight_validator.py) | `MeasurementWeightValidator`: validation of optional positive weights |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
