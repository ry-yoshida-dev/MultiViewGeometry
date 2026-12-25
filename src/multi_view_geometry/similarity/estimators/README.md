# estimators

## Overview

Estimators of a similarity transform from all point pairs.

## Components

| Component | Description |
|---|---|
| [closed_form.py](closed_form.py) | `ClosedFormSimilarityEstimator`: batched Umeyama or Horn under constraints, with the unmeasured directions of partial targets filled from the transform |
| [mahalanobis.py](mahalanobis.py) | `MahalanobisSimilarityEstimator`: maximum likelihood under the full information of every target, by Gauss-Newton from the closed form |
