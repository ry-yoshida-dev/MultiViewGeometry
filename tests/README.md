# tests

## Overview

Pytest suite for the `multi_view_geometry` package. Synthetic scenes cover ordinary, planar, and omnidirectional views, with noise and outliers.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Two-view scenes, noise, outliers, and rotation errors |
| [test_pose.py](test_pose.py) | Transforms, centers, inverses, parameters, and validation of poses |
| [test_data.py](test_data.py) | Ray pairs, point rays, and view rays: unit scaling and validation |
| [test_relative_pose.py](test_relative_pose.py) | Minimal solutions, decompositions, residuals, refinement, and consensus with outliers |
| [test_absolute_pose.py](test_absolute_pose.py) | P3P solutions, screening, residuals, retraction, and consensus with outliers |
| [test_triangulation.py](test_triangulation.py) | Two-ray intersections, consensus, weighted solutions, and batched triangulation |
| [test_weighted_refinement.py](test_weighted_refinement.py) | Settings and weight validation of the refinement |
