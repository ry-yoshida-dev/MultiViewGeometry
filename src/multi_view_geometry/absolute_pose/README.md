# absolute_pose

## Overview

Pose of a calibrated camera from rays toward known points, as a sample consensus solver.

## Components

| Component | Description |
|---|---|
| [p3p_solver.py](p3p_solver.py) | `P3PSolver`: up to four poses from three rays, and refinement about the camera center |
| [reprojection_angle_residual_calculator.py](reprojection_angle_residual_calculator.py) | `ReprojectionAngleResidualCalculator`: angle between each ray and the ray toward its point |
