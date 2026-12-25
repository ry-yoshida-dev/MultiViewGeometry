# robust

## Overview

Robust kernels ρ of squared residual norms, with the reweighting factors ``ρ'`` that iteratively reweighted least squares and the positioning solver use.

## Components

| Component | Description |
|---|---|
| [kernel.py](kernel.py) | `RobustKernel`: abstract kernel with its costs, weights, and convexity |
| [scaled_kernel.py](scaled_kernel.py) | `ScaledRobustKernel`: abstract kernel with a validated width |
| [squared.py](squared.py) | `SquaredRobustKernel`: plain least squares, the only kernel without a width |
| [scaled_kernels/](scaled_kernels/README.md) | Huber, soft L1, Cauchy, Geman-McClure, and half-norm kernels |
| [kernel_method.py](kernel_method.py) | `RobustKernelMethod`: choice of a kernel, built with its width |
