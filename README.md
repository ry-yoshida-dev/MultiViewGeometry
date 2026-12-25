# MultiViewGeometry

## Overview

Minimal solvers for the geometry of calibrated cameras, built for [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus). They work on unit rays instead of normalized image coordinates, so any camera model works, including fisheye lenses that see more than a hemisphere: unproject pixels to rays first.

| Problem | Solver | Data | Sample | Models per sample | Residual calculator (radians) |
|---|---|---|---|---|---|
| Relative pose | `FivePointRelativePoseSolver` | `RayPairs` | 5 | up to 10 | `EpipolarResidualCalculator` |
| Relative pose | `EightPointRelativePoseSolver` | `RayPairs` | 8 | 1 | `EpipolarResidualCalculator` |
| Absolute pose | `P3PSolver` | `PointRays` | 3 | up to 4 | `ReprojectionAngleResidualCalculator` |
| Homography (planar scene or pure rotation) | `HomographySolver` | `RayPairs` | 4 | 1 | `HomographyResidualCalculator` |
| Triangulation | `TriangulationSolver` | `ViewRays` | 2 | 1 | `TriangulationResidualCalculator` |

Residuals are angles, so divide a pixel threshold by the focal length. Each solver keeps only the poses that put the sample in front of the cameras. Its weighted refinement starts from the model of the previous round, when SampleConsensus passes one, or from well-spread minimal samples, and minimizes smooth angular residuals by Levenberg-Marquardt with analytic Jacobians; relative poses also start from the linear eight-point solution, so planar scenes work. Homographies keep their sign, so they too work beyond 90 degrees; `HomographyDecomposition` splits one into the poses and plane normals that see the plane in front of both cameras, or recognizes a pure rotation. `RayTriangulator` intersects the rays of many points at once, with triangulation angles and validity, and `TriangulationAngles` gives the angles of points already known.

For many cameras, as in global structure from motion, `GlobalRotationAverager` turns relative rotations into global ones (GLOMAP: a start, then L1 and robust reweighted refinement), and `GlobalPositioner` turns the rotated rays into camera centers and points without relative scales: GLOMAP's joint positioning of cameras and points, translation averaging of relative directions followed by triangulation, or both, with BATA or LUD residuals. Both take plain arrays and report cameras they cannot determine instead of guessing them.

`SimilarityAligner` fits the similarity transform that maps source points, such as a reconstruction, onto measured targets, such as GNSS fixes, control points, or another reconstruction. It finds the maximum likelihood under each target's 3 × 3 information, by Gauss-Newton or by Umeyama's or Horn's closed form re-solved and finished by Gauss-Newton, with free, vertical-axis, or fixed rotation and free or fixed scale, and robustly by sample consensus with `SimilaritySolver`. Targets measured in some directions only, such as fixes without a height or levelled heights without a position, contribute those directions alone, and the result reports the redundancy, the variance factor, and the covariance of the parameters.

Each choice of algorithm is one enum, with its trade-offs in the member docstrings:

| Enum | Members (default first) | Used by |
|---|---|---|
| `EpipolarDistance` | `ANGULAR` (exact rotation onto an epipolar plane), `SAMPSON` (first order) | `EpipolarResidualCalculator`, relative pose solvers |
| `P3PMethod` | `LAMBDA_TWIST` (Persson and Nordberg, 2018), `GRUNERT` (quartic by companion eigenvalues) | `P3PSolver` |
| `HomographyDistance` | `SAMPSON` (both rays, to first order), `TRANSFER` (exact angle in the second view) | `HomographyResidualCalculator`, `HomographySolver` |
| `HomographyDecompositionMethod` | `FAUGERAS` (Faugeras and Lustman, 1988; singular value decomposition), `MALIS_VARGAS` (Malis and Vargas, 2007; as in COLMAP) | `HomographyDecomposition` |
| `TriangulationMethod` | `OPTIMAL_ANGULAR` (Lee and Civera, 2019; Gauss-Newton for more rays), `INVERSE_DEPTH_WEIGHTED_MIDPOINT`, `MIDPOINT` | `TriangulationSolver`, `RayTriangulator` |
| `RotationInitializationMethod` | `CHORDAL` (least squares over all measurements), `SPANNING_TREE` (GLOMAP's start) | `GlobalRotationAverager` |
| `L1SolverMethod` | `ADMM` (GLOMAP's L1 solver), `IRLS` (reweighted least squares to a tolerance) | `L1SolverMethod.build`, for the `l1_solver` of `RotationAveragingParameters` |
| `PositioningMeasurements` | `POINTS` (GLOMAP; cameras and points together), `CAMERAS` (translation averaging), `POINTS_AND_CAMERAS` | `PositioningMeasurements.build`, `GlobalPositioningParameters.defaults` |
| `DirectionResidual` | `BATA` (Zhuang et al., 2018), `LUD` (Özyeşil and Singer, 2015) | `GlobalPositioningParameters` |
| `PositionInitializationMethod` | `LINEAR` (ShapeFit objective by reweighted linear solves), `RANDOM` (GLOMAP's start) | `PositionInitializationMethod.build`, for the `initializer` of `GlobalPositioningParameters` |
| `RobustKernelMethod` | `SQUARED`, `HUBER`, `SOFT_L1`, `CAUCHY`, `GEMAN_MCCLURE`, `HALF_NORM` (smooth ℓ½) | `RobustKernelMethod.build`, for the `kernel` of the averaging and positioning parameters |
| `LinearSystemMethod` | `AUTOMATIC` (dense or sparse by the predicted fill-in), `DENSE_CHOLESKY`, `SPARSE_LU`, `CONJUGATE_GRADIENT` (block-Jacobi preconditioned) | `LinearSystemMethod.build`, for the `linear_solver` of the averaging and positioning parameters |
| `DerivativeMethod` | `ANALYTIC`, `CENTRAL_DIFFERENCE` (to verify a model's Jacobians) | `WeightedRefinement` |
| `SimilarityMethod` | `MAHALANOBIS` (maximum likelihood under each target's information by Gauss-Newton), `CLOSED_FORM` (Umeyama or Horn, re-solved and finished at the same maximum likelihood) | `SimilarityMethod.build`, for the `estimator` of `SimilarityAligner` |
| `ScaleEstimator` | `LEAST_SQUARES` (Umeyama, 1991), `SYMMETRIC` (Horn, 1987; inverse-consistent) | `ClosedFormSimilarityEstimator` |
| `RotationConstraint` / `ScaleConstraint` | `FREE`, `VERTICAL_AXIS`, `FIXED` / `FREE`, `FIXED` | `AlignmentConstraints` |
| `AlignmentDistance` | `MAHALANOBIS` (standard deviations), `EUCLIDEAN` (target units) | `SimilarityResidualCalculator`, `RobustAlignmentParameters` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/MultiViewGeometry.git
```

## Usage

```python
import numpy as np
from sample_consensus import MagsacEvaluatorConfig, SACRunner

from multi_view_geometry import (
    EpipolarResidualCalculator,
    FivePointRelativePoseSolver,
    HomographyDecomposition,
    HomographyResidualCalculator,
    HomographySolver,
    P3PSolver,
    PointRays,
    RayPairs,
    RayTriangulator,
    ReprojectionAngleResidualCalculator,
    TriangulationAngles,
    ViewRays,
)

generator = np.random.default_rng(0)
points = generator.uniform([-5.0, -5.0, 5.0], [5.0, 5.0, 11.0], (200, 3))
second_center = np.array([1.0, 0.0, 0.0])
first_rays = points  # rays need not be unit length
second_rays = points - second_center  # the second camera is shifted, not rotated
second_rays[:50] = generator.normal(size=(50, 3))  # wrong matches
threshold = 1.0 / 500.0  # one pixel at a focal length of 500 pixels

relative = SACRunner(
    solver=FivePointRelativePoseSolver(),
    residual_calculator=EpipolarResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=threshold),
    seed=0,
).run(RayPairs(first_rays, second_rays))
print(
    relative.model.translation.round(3) + 0.0
)  # [-1.  0.  0.]: a direction, the scale is unknown
print(relative.inlier_count)  # 150

# Absolute pose of the second camera from its rays to the known points.
absolute = SACRunner(
    solver=P3PSolver(),
    residual_calculator=ReprojectionAngleResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=threshold),
    seed=0,
).run(PointRays(second_rays, points))
print(absolute.model.center.round(3) + 0.0)  # [1. 0. 0.]

# Triangulate the inliers from both cameras.
inliers = relative.inlier_indices
centers = np.repeat(np.array([[0.0, 0.0, 0.0], second_center]), len(inliers), axis=0)
directions = np.concatenate([first_rays[inliers], second_rays[inliers]])
point_indices = np.tile(np.arange(len(inliers)), 2)
triangulated = RayTriangulator().triangulate(
    ViewRays(centers, directions), point_indices
)
print(np.allclose(triangulated.points, points[inliers]))  # True
# Triangulation angles of known points need no triangulation.
angles = TriangulationAngles.largest(
    triangulated.points[point_indices] - centers, point_indices
)
print(np.allclose(angles, triangulated.triangulation_angles))  # True

# A plane z = 8: a homography, split into the poses that see the plane in front.
plane = np.column_stack([generator.uniform(-5.0, 5.0, (200, 2)), np.full(200, 8.0)])
planar = RayPairs(plane, plane - second_center)
homography = SACRunner(
    solver=HomographySolver(),
    residual_calculator=HomographyResidualCalculator(),
    evaluator_config=MagsacEvaluatorConfig(threshold=threshold),
    seed=0,
).run(planar)
inlier_pairs = RayPairs(
    planar.first[homography.inlier_indices], planar.second[homography.inlier_indices]
)
for planar_pose in HomographyDecomposition().poses(homography.model, inlier_pairs):
    # [-0.125  0.     0.   ]: the translation over the distance of the plane
    print(planar_pose.pose.translation.round(3) + 0.0)
```

```python
import numpy as np

from multi_view_geometry import (
    GlobalPositioner,
    GlobalRotationAverager,
    ObservationRays,
    RelativeRotations,
)

# Relative rotations R_j R_i^T of camera pairs: global rotations, the first fixed.
pairs = np.array([[0, 1], [1, 2], [0, 2]])
turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
matrices = np.stack([turn, turn, turn @ turn])
rotations = GlobalRotationAverager().average(RelativeRotations(pairs, matrices, 3))
print(np.allclose(rotations.rotations[2], turn @ turn))  # True

# World-frame rays from three cameras to 20 points: centers and points up to scale.
generator = np.random.default_rng(0)
centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
points = generator.uniform([-3.0, -3.0, 4.0], [3.0, 3.0, 8.0], (20, 3))
camera_indices = np.repeat(np.arange(3), 20)
point_indices = np.tile(np.arange(20), 3)
rays = points[point_indices] - centers[camera_indices]
positions = GlobalPositioner().position(
    ObservationRays(camera_indices, point_indices, rays, 3, 20)
)
print(positions.is_converged, positions.centers.shape)  # True (3, 3)
```
