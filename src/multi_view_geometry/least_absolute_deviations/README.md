# least_absolute_deviations

## Overview

Least absolute deviations ``min_X Σ |A X − B|`` with a sparse matrix A, the L1 stage of rotation averaging.

## Components

| Component | Description |
|---|---|
| [l1_problem.py](l1_problem.py) | `L1Problem`: the matrix with its normal system, analysed and factorized once |
| [l1_solution.py](l1_solution.py) | `L1Solution`: solution, iterations, and convergence |
| [l1_solver.py](l1_solver.py) | `L1Solver`: interface of the solvers |
| [l1_solvers/](l1_solvers/README.md) | ADMM and reweighted least squares |
| [l1_solver_method.py](l1_solver_method.py) | `L1SolverMethod`: choice of a solver |
