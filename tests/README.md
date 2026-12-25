# tests

## Overview

Pytest suite for the `multi_view_geometry` package. Synthetic scenes cover ordinary, planar, omnidirectional, and purely rotating views, and graphs of many cameras, with noise and outliers.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Two-view scenes, noise, outliers, and rotation errors |
| [test_pose.py](test_pose.py) | Transforms, centers, inverses, parameters, and validation of poses |
| [test_data.py](test_data.py) | Ray pairs, point rays, and view rays: unit scaling and validation |
| [test_relative_pose.py](test_relative_pose.py) | Minimal solutions, decompositions, exact and Sampson distances, refinement, and consensus with outliers |
| [test_absolute_pose.py](test_absolute_pose.py) | P3P solutions of each method in generic, narrow, far, and degenerate scenes, residuals, retraction, and consensus with outliers |
| [test_homography.py](test_homography.py) | Minimal and linear homographies in generic, fronto-parallel, oblique, wide-angle, and pure-rotation scenes, screening, both distances, consensus with outliers, and both decompositions |
| [test_triangulation.py](test_triangulation.py) | Intersections and angular costs of each method, ray groups, triangulation angles, consensus, weighted solutions, and batched triangulation |
| [similarity_scene.py](similarity_scene.py) | A random similarity with source points and anisotropically noisy targets |
| [world_points.py](world_points.py) | `WorldPoints`: points that follow a transform of the world |
| [test_similarity_transform.py](test_similarity_transform.py) | Inverse, composition, batches, posed objects, and validation of similarity transforms |
| [test_similarity_alignment.py](test_similarity_alignment.py) | Closed-form and Mahalanobis estimates under constraints, partial targets with and without a full point, conditioning, units, batched Gauss-Newton, and the precision of the result |
| [test_similarity_consensus.py](test_similarity_consensus.py) | Robust alignment with every evaluator, distance, and sampling, rows, screening, and degenerate samples |
| [multi_view_scenes.py](multi_view_scenes.py) | Many-camera scenes: rotations, camera graphs, relative rotations, positioning scenes, and gauge-free errors |
| [test_rotation_averaging.py](test_rotation_averaging.py) | Exact recovery, noise, outliers, components, starts, refinement, and validation of rotation averaging |
| [test_global_positioning.py](test_global_positioning.py) | Exact recovery, noise, outlier rays and directions, degenerate and disconnected scenes, short tracks, the solver, and validation of each positioning method |
| [test_rigid_body_finder.py](test_rigid_body_finder.py) | Rigid bodies from triangles, quadrilaterals, and shared nodes, and degenerate configurations |
| [test_graph_edges.py](test_graph_edges.py) | Components and adjacency of graphs, and the linear solvers |
| [test_robust_kernel.py](test_robust_kernel.py) | Costs and weights of the robust kernels |
| [test_weighted_refinement.py](test_weighted_refinement.py) | Settings, weight validation, and warm starts of the refinement |
| [test_linear_algebra.py](test_linear_algebra.py) | Tangent bases of unit vectors |
| [test_ray_conditioning.py](test_ray_conditioning.py) | Whitening of narrow, wide, and planar rays |
| [test_linearization.py](test_linearization.py) | Analytic Jacobians of every model against central differences |
| [test_focal_calibration.py](test_focal_calibration.py) | Fetzer residuals at the true focal lengths, view graph calibration from wrong starts with held cameras and with one shared camera, undetermined focal lengths of fixating cameras, the change ratio, flagged inconsistent pairs, the epipolar fit of rays, and validation |
