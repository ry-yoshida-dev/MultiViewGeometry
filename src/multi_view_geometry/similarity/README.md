# similarity

## Overview

Similarity transforms between point sets, such as a reconstruction and measured world positions or two reconstructions: closed-form and maximum-likelihood estimators under rotation and scale constraints, for targets with full, anisotropic, or partial accuracy, and robust alignment by sample consensus.

## Components

| Component | Description |
|---|---|
| [transform.py](transform.py) | `Similarity`: scale, rotation, and translation, applied to points and cameras |
| [transforms.py](transforms.py) | `Similarities`: a batch of transforms as rows of parameters |
| [world_transformable.py](world_transformable.py) | `WorldTransformable`: cameras and poses that follow a transform of the world |
| [point_correspondences.py](point_correspondences.py) | `PointCorrespondences`: source points and measured targets with information matrices, their weights, ranks, and the parts the closed form fills |
| [rotation_constraint.py](rotation_constraint.py) | `RotationConstraint`: free, vertical-axis, or fixed rotation |
| [scale_constraint.py](scale_constraint.py) | `ScaleConstraint`: free or fixed scale |
| [constraints.py](constraints.py) | `AlignmentConstraints`: the constraints with their fixed values and minimal sample size |
| [scale_estimator.py](scale_estimator.py) | `ScaleEstimator`: Umeyama's least-squares or Horn's symmetric scale |
| [estimator.py](estimator.py) | `SimilarityEstimator`: interface of estimators from all pairs |
| [estimators/](estimators/README.md) | Closed-form and Mahalanobis estimators |
| [method.py](method.py) | `SimilarityMethod`: choice of estimator |
| [linearization.py](linearization.py) | `SimilarityLinearization`: Jacobians, normal equations, and covariance of the free parameters, for one group of pairs or a batch |
| [gauss_newton_refiner.py](gauss_newton_refiner.py) | `GaussNewtonSimilarityRefiner`: batched Gauss-Newton on the Mahalanobis cost, stopped on the Newton decrement |
| [solver.py](solver.py) | `SimilaritySolver`: batched minimal and weighted solutions for sample consensus |
| [correspondence_rows.py](correspondence_rows.py) | `CorrespondenceRows`: layout of point pairs as consensus rows |
| [distance.py](distance.py) | `AlignmentDistance`: Mahalanobis or Euclidean distance of a pair |
| [residual_calculator.py](residual_calculator.py) | `SimilarityResidualCalculator`: the distance of every pair under candidate transforms |
| [robust_parameters.py](robust_parameters.py) | `RobustAlignmentParameters`: evaluator, distance, threshold, sampling, and termination of the consensus |
| [aligner.py](aligner.py) | `SimilarityAligner`: fits a transform, robustly if asked, and measures the error of every pair |
| [result.py](result.py) | `AlignmentResult`: the transform, inliers, errors, redundancy, and the covariance of its parameters and of transformed points |
