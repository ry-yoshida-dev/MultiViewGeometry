# homography

## Overview

Homographies between the rays of two calibrated cameras, for planar scenes and pure rotations, as a sample consensus solver, and their split into relative poses and planes.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `HomographySolver`: one homography from four ray pairs, the whitened linear solution, and refinement on the sphere of unit matrices |
| [residual_calculator.py](residual_calculator.py) | `HomographyResidualCalculator`: angular distance of ray pairs to a homography |
| [distance.py](distance.py) | `HomographyDistance`: Sampson or transfer distance, with their trade-offs |
| [transfer.py](transfer.py) | `HomographyTransfer`: distances by bilinear forms, residual vectors, and their exact Jacobians |
| [matrices.py](matrices.py) | `HomographyMatrices`: projective-basis solutions, sample spreads, constraint rows, orientation, and tangents |
| [matrix.py](matrix.py) | `HomographyMatrix`: an oriented homography with its baseline ratio, transfer, and inverse |
| [decomposition.py](decomposition.py) | `HomographyDecomposition`: physically valid poses of a homography, or its pure rotation |
| [decomposition_method.py](decomposition_method.py) | `HomographyDecompositionMethod`: Faugeras or Malis and Vargas, with their trade-offs |
| [decomposer.py](decomposer.py) | `HomographyDecomposer`: interface of the decomposition methods |
| [decomposers/](decomposers/README.md) | Faugeras and Malis-Vargas decomposers |
| [planar_poses.py](planar_poses.py) | `PlanarPoses`: the four splits of each homography and their visibility |
| [planar_pose.py](planar_pose.py) | `PlanarPose`: one relative pose with its plane normal and support |
