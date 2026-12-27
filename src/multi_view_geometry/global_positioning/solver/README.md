# solver

## Overview

The robust Levenberg-Marquardt solve of positions and scales: the residuals, the reduced systems, steps, rejection of inconsistent rays, and the solution.

## Components

| Component | Description |
|---|---|
| [direction_solver.py](direction_solver.py) | `DirectionSolver`: robust Levenberg-Marquardt over positions and scales |
| [direction_step.py](direction_step.py) | `DirectionStep`: one clipped step with its predicted decrease and the projected gradient |
| [direction_solution.py](direction_solution.py) | `DirectionSolution`: positions, scales, cost, and convergence |
| [direction_residual.py](direction_residual.py) | `DirectionResidual`: choice of the BATA or LUD residual |
| [direction_residual_function.py](direction_residual_function.py) | `DirectionResidualFunction`: interface of the residual forms |
| [direction_residual_functions/](direction_residual_functions/README.md) | The BATA and LUD residuals |
| [measurement_rejector.py](measurement_rejector.py) | `MeasurementRejector`: rays to points that leave the solve while inconsistent, so that points cannot escape along outliers |
| [rejection_scope.py](rejection_scope.py) | `RejectionScope`: whether an inconsistent point loses all its rays or its outlier only, with the measured trade-off |
| [block_laplacian.py](block_laplacian.py) | `BlockLaplacianSolver`: solves with a Laplacian of 3x3 blocks, the eliminated nodes removed first |
| [schur_pattern.py](schur_pattern.py) | `SchurPattern`: sparsity of the reduced system, computed once per graph |
