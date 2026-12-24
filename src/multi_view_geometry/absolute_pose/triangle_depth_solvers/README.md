# triangle_depth_solvers

## Overview

Candidate depths of three known points along the rays that see them, one class per `P3PMethod`.

## Components

| Component | Description |
|---|---|
| [lambda_twist.py](lambda_twist.py) | `LambdaTwistTriangleDepthSolver`: a degenerate pencil of the depth equations split into planes |
| [grunert.py](grunert.py) | `GrunertTriangleDepthSolver`: a quartic in a depth ratio, by companion eigenvalues |
