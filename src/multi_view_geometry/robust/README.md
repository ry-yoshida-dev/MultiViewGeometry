# robust

## Overview

Robust kernels ρ of squared residual norms, with the reweighting factors ``ρ'`` that iteratively reweighted least squares and the positioning solver use.

## Components

| Component | Description |
|---|---|
| [robust_kernel.py](robust_kernel.py) | `RobustKernel`: abstract kernel with its costs, weights, and convexity |
| [scaled_robust_kernel.py](scaled_robust_kernel.py) | `ScaledRobustKernel`: abstract kernel with a validated width |
| [robust_kernels/](robust_kernels/README.md) | Squared, Huber, soft L1, Cauchy, Geman-McClure, and half-norm kernels |
| [robust_kernel_method.py](robust_kernel_method.py) | `RobustKernelMethod`: choice of a kernel, built with its width |
