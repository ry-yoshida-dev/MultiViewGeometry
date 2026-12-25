# linear_system_solvers

## Overview

The solvers behind `LinearSystemMethod`.

## Components

| Component | Description |
|---|---|
| [automatic.py](automatic.py) | `AutomaticLinearSystemSolver`: dense or sparse factorization by the predicted fill-in |
| [dense_cholesky.py](dense_cholesky.py) | `DenseCholeskyLinearSystemSolver`: LAPACK Cholesky of the dense matrix |
| [sparse_lu.py](sparse_lu.py) | `SparseLULinearSystemSolver`: SuperLU in symmetric mode with a precomputed ordering |
| [conjugate_gradient.py](conjugate_gradient.py) | `ConjugateGradientLinearSystemSolver`: block-Jacobi preconditioned conjugate gradients |
