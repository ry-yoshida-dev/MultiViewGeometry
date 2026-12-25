# focal_calibration

## Overview

Focal lengths of many cameras from the fundamental matrices of their pairs, GLOMAP's view graph calibration with the residuals of Fetzer et al., and the rank-two epipolar fit that gives those matrices from rays computed with uncertain focal lengths. Arrays in and out, without camera models.

## Components

| Component | Description |
|---|---|
| [calibrator.py](calibrator.py) | `FocalCalibrator`: Cauchy-robust refinement of one focal length per camera, with GLOMAP's ratio check and pair consistency, and a check that the pairs determine it |
| [fetzer_residual.py](fetzer_residual.py) | `FetzerResidual`: coefficients per pair, computed once, and the two relative residuals of each pair |
| [result.py](result.py) | `FocalCalibrationResult`: focal lengths, which were refined, their uncertainties, pair residuals and consistency, and convergence |
| [epipolar_fit.py](epipolar_fit.py) | `EpipolarFit`: normalized eight-point fit of a rank-two epipolar matrix to rays |
