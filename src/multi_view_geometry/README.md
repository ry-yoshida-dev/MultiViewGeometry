# multi_view_geometry

## Overview

Ray-based geometry of calibrated cameras: input data, poses, the shared weighted refinement, and the solvers grouped by problem.

## Components

| Component | Description |
|---|---|
| [relative_pose/](relative_pose/README.md) | Relative pose of two cameras from ray pairs |
| [absolute_pose/](absolute_pose/README.md) | Camera pose from rays to known points |
| [homography/](homography/README.md) | Homographies of planar scenes and pure rotations, and their split into poses |
| [triangulation/](triangulation/README.md) | Points from rays of several views |
| [refinement/](refinement/README.md) | Weighted Levenberg-Marquardt refinement shared by the solvers |
| [pose.py](pose.py) | `Pose`: rigid transform with its rotation, translation, center, and inverse |
| [pose_parameters.py](pose_parameters.py) | `PoseParameters`: poses as flat parameter rows for the solvers |
| [ray_pairs.py](ray_pairs.py) | `RayPairs`: corresponding rays of two cameras |
| [point_rays.py](point_rays.py) | `PointRays`: camera rays toward known points |
| [view_rays.py](view_rays.py) | `ViewRays`: world rays from camera centers |
| [directions.py](directions.py) | `Directions`: validation of 3D vectors and scaling to unit length |
| [ray_depths.py](ray_depths.py) | `RayDepths`: depths of the closest points of two rays |
| [ray_conditioning.py](ray_conditioning.py) | `RayConditioning`: whitening of rays, the conditioning of linear solvers on the sphere |
| [ray_angles.py](ray_angles.py) | `RayAngles`: angles in the chord form and smooth differences between rays |
| [linear_algebra.py](linear_algebra.py) | `LinearAlgebra`: batched small-matrix kernels, closed-form products, tangent bases, and solves with float64 result types |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
