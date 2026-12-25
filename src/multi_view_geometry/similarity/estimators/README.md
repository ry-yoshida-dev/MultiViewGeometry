# estimators

## Overview

Estimators of a similarity transform from all point pairs.

## Components

| Component | Description |
|---|---|
| [closed_form.py](closed_form.py) | `ClosedFormSimilarityEstimator`: batched Umeyama or Horn under constraints, with the weaker directions of each target filled from the transform and re-solved, then finished by Gauss-Newton at the maximum likelihood |
| [mahalanobis.py](mahalanobis.py) | `MahalanobisSimilarityEstimator`: maximum likelihood under the full information of every target, by Gauss-Newton from the closed form |
