# refinement

## Overview

Least-squares fitting of a model to weighted rows, shared by every solver: starting models, then Levenberg-Marquardt on the manifold of the model.

## Components

| Component | Description |
|---|---|
| [weighted_model_refiner.py](weighted_model_refiner.py) | `WeightedModelRefiner`: starting models and Levenberg-Marquardt for weighted rows |
| [refinable_model.py](refinable_model.py) | `RefinableModel`: what a solver provides to the weighted refinement |
| [linearization.py](linearization.py) | `Linearization`: residuals of a model and their Jacobians |
| [derivative_method.py](derivative_method.py) | `DerivativeMethod`: analytic Jacobians or central differences |
