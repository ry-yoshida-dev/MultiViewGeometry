# absolute_pose

## Overview

Pose of a calibrated camera from rays toward known points, as a sample consensus solver.

## Components

| Component | Description |
|---|---|
| [p3p_solver.py](p3p_solver.py) | `P3PSolver`: up to four poses from three rays, and refinement about the camera center |
| [p3p_method.py](p3p_method.py) | `P3PMethod`: Lambda Twist or Grunert, with their trade-offs |
| [triangle_depth_solver.py](triangle_depth_solver.py) | `TriangleDepthSolver`: interface of the candidate depth solvers |
| [triangle_depth_solvers/](triangle_depth_solvers/README.md) | Lambda Twist and Grunert depth solvers |
| [sample_triangles.py](sample_triangles.py) | `SampleTriangles`: cosines, chords, and squared sides of minimal samples |
| [law_of_cosines.py](law_of_cosines.py) | `LawOfCosines`: residuals and Newton refinement of the depths in the chord form |
| [three_point_alignment.py](three_point_alignment.py) | `ThreePointAlignment`: the pose that maps three points onto their camera points, without a decomposition |
| [reprojection_angle_residual_calculator.py](reprojection_angle_residual_calculator.py) | `ReprojectionAngleResidualCalculator`: angle between each ray and the ray toward its point |
