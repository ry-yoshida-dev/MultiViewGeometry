# linear_systems

## Overview

Solvers of the sparse symmetric positive definite systems that each step of rotation averaging and global positioning reduces to, with the analysis of their sparsity done once per problem.

## Components

| Component | Description |
|---|---|
| [method.py](method.py) | `LinearSystemMethod`: automatic, dense Cholesky, sparse LU, or conjugate gradients, with their trade-offs |
| [solver.py](solver.py) | `LinearSystemSolver`: interface of the solvers, with the preparation for a sparsity pattern |
| [solvers/](solvers/README.md) | The solvers |
| [solution.py](solution.py) | `LinearSystemSolution`: solutions, convergence, and iterations |
