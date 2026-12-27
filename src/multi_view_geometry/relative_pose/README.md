# relative_pose

## Overview

Relative pose of two calibrated cameras from corresponding rays, as sample consensus solvers.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `RelativePoseSolver`: rows, weighted refinement, and pose selection shared by the minimal solvers |
| [solvers/](solvers/README.md) | Five-point and eight-point minimal solvers |
| [epipolar_residual_calculator.py](epipolar_residual_calculator.py) | `EpipolarResidualCalculator`: epipolar distance on the unit sphere |
| [epipolar_distance.py](epipolar_distance.py) | `EpipolarDistance`: exact angular or Sampson distance, with their trade-offs |
| [epipolar_terms.py](epipolar_terms.py) | `EpipolarTerms`: algebraic errors and traces by matrix products, with derivatives |
| [essential_matrix_algebra.py](essential_matrix_algebra.py) | `EssentialMatrixAlgebra`: construction, decomposition, and cheirality of essential matrices |
| [five_point_polynomials.py](five_point_polynomials.py) | `FivePointPolynomials`: constraint coefficients, action matrices, and root polishing of the five-point problem |
