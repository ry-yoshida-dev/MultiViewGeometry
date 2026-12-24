# rotation_averaging

## Overview

Global rotations of many cameras from noisy relative rotations with outliers, as in GLOMAP (Pan et al., 2024): a start from a spanning tree or the chordal relaxation, then L1 and robust reweighted refinement in the tangent space.

## Components

| Component | Description |
|---|---|
| [averager.py](averager.py) | `GlobalRotationAverager`: start, refinement, and the result per camera |
| [parameters.py](parameters.py) | `RotationAveragingParameters`: start, iteration limits, kernels, and solver, with the sources of their defaults |
| [relative_rotations.py](relative_rotations.py) | `RelativeRotations`: camera pairs, their relative rotations `R_j R_i^T`, and weights |
| [initialization_method.py](initialization_method.py) | `RotationInitializationMethod`: chordal relaxation or spanning tree, with their trade-offs |
| [rotation_initializer.py](rotation_initializer.py) | `RotationInitializer`: interface of the starts |
| [rotation_initializers/](rotation_initializers/README.md) | The starts |
| [tangent_refinement.py](tangent_refinement.py) | `TangentRefinement`: reweighted Gauss-Newton steps on the rotation errors, by one scalar Laplacian solve each |
| [refinement_progress.py](refinement_progress.py) | `RefinementProgress`: refined rotations, iterations, and convergence |
| [result.py](result.py) | `RotationAveragingResult`: rotations, components, residual angles, and convergence |
