# scaled_robust_kernels

## Overview

Implementations of `ScaledRobustKernel`, the kernels with a width.

## Components

| Component | Description |
|---|---|
| [huber.py](huber.py) | `HuberRobustKernel`: quadratic, then linear |
| [soft_l1.py](soft_l1.py) | `SoftL1RobustKernel`: smooth L1 norm |
| [cauchy.py](cauchy.py) | `CauchyRobustKernel`: logarithmic, slowly redescending |
| [geman_mcclure.py](geman_mcclure.py) | `GemanMcClureRobustKernel`: bounded |
| [half_norm.py](half_norm.py) | `HalfNormRobustKernel`: smooth ℓ½ norm |
