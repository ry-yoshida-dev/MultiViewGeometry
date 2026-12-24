# relative_pose

## Overview

Relative pose of two calibrated cameras from corresponding rays, as sample consensus solvers.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `RelativePoseSolver`: rows, weighted refinement, and pose selection shared by the minimal solvers |
| [solvers/](solvers/README.md) | Five-point and eight-point minimal solvers |
| [epipolar_residual_calculator.py](epipolar_residual_calculator.py) | `EpipolarResidualCalculator`: Sampson distance on the unit sphere |
| [essential_matrices.py](essential_matrices.py) | `EssentialMatrices`: construction, decomposition, and cheirality of essential matrices |
