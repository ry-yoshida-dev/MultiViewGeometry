# linear_systems

## Overview

Solvers of the sparse symmetric positive definite systems that each step of rotation averaging and global positioning reduces to, with the analysis of their sparsity done once per problem.

## Components

| Component | Description |
|---|---|
| [linear_system_method.py](linear_system_method.py) | `LinearSystemMethod`: automatic, dense Cholesky, sparse LU, or conjugate gradients, with their trade-offs |
| [linear_system_solver.py](linear_system_solver.py) | `LinearSystemSolver`: interface of the solvers, with the preparation for a sparsity pattern |
| [linear_system_solvers/](linear_system_solvers/README.md) | The solvers |
| [linear_system_solution.py](linear_system_solution.py) | `LinearSystemSolution`: solutions, convergence, and iterations |
