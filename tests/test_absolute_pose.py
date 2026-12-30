import math

import numpy as np
import pytest
from array_type import Float64Array
from sample_consensus import MagsacEvaluatorParameters, SACRunner

from multi_view_geometry import (
    P3PMethod,
    P3PSolver,
    PointRays,
    ReprojectionAngleResidualCalculator,
)
from multi_view_geometry.pose_parameters import PoseParameters

from .conftest import (
    add_noise,
    random_rotation,
    replace_with_outliers,
    rotation_errors,
    unit,
)

SIGMA = 1.0 / 500.0


def scene(
    seed: int, count: int = 40, is_planar: bool = False
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array]:
    generator = np.random.default_rng(seed)
    rotation = random_rotation(generator)
    center = np.array([100.0, 200.0, 50.0])
    points = center + unit(generator.normal(size=(count, 3))) * generator.uniform(
        5.0, 50.0, (count, 1)
    )
    if is_planar:
        points[:, 2] = 0.0
    rays = unit((points - center) @ rotation.T)
    return rotation, center, rays, points


def errors(
    parameters: Float64Array, rotation: Float64Array, center: Float64Array
) -> Float64Array:
    rotations = PoseParameters.rotations(parameters)
    translations = PoseParameters.translations(parameters)
    centers = -np.squeeze(np.swapaxes(rotations, -1, -2) @ translations[..., None], -1)
    angles = rotation_errors(rotations, rotation)
    return angles + np.linalg.norm(centers - center, axis=-1)


@pytest.mark.parametrize("is_planar", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_p3p_recovers_the_pose_from_each_sample(seed: int, is_planar: bool) -> None:
    rotation, center, rays, points = scene(seed, is_planar=is_planar)
    rows = PointRays(rays, points).rows
    solver = P3PSolver()
    generator = np.random.default_rng(seed)
    for _ in range(10):
        sample = rows[generator.choice(len(rows), 3, replace=False)][np.newaxis]
        assert solver.screen_samples(sample)[0]
        poses = solver.solve_minimal(sample)
        assert 1 <= len(poses) <= 4
        assert np.min(errors(poses, rotation, center)) < 1e-4


@pytest.mark.parametrize("width", [1e-5, 1e-6, 1e-7])
def test_nearly_collinear_points_give_rotations(width: float) -> None:
    # As points on an edge with rounded coordinates, which pass the screening.
    generator = np.random.default_rng(0)
    solver = P3PSolver()
    for _ in range(20):
        rotation = random_rotation(generator)
        points = generator.uniform(-3.0, 3.0, (3, 3)) * [1.0, width, width]
        rays = unit(points @ rotation.T + [0.0, 0.0, 8.0])
        rows = PointRays(rays, points).rows[np.newaxis]
        rotations = PoseParameters.rotations(solver.solve_minimal(rows))
        identities = np.broadcast_to(np.eye(3), rotations.shape)
        np.testing.assert_allclose(
            np.swapaxes(rotations, 1, 2) @ rotations, identities, atol=1e-9
        )


def test_screening_rejects_collinear_points() -> None:
    rays = unit(np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0]]))
    collinear = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [2.0, 0.0, 5.0]])
    rows = PointRays(rays, collinear).rows[np.newaxis]
    assert not P3PSolver().screen_samples(rows)[0]


def test_residual_is_the_ray_angle() -> None:
    rotation, center, rays, points = scene(3)
    truth = PoseParameters.pack(rotation, -rotation @ center)[np.newaxis]
    calculator = ReprojectionAngleResidualCalculator()
    np.testing.assert_allclose(
        calculator.calculate(truth, PointRays(rays, points).rows), 0.0, atol=1e-7
    )
    behind = calculator.calculate(truth, PointRays(-rays, points).rows)
    np.testing.assert_allclose(behind, np.pi, atol=1e-7)


def test_retract_rotates_about_the_center() -> None:
    rotation, center, _, _ = scene(4)
    parameters = PoseParameters.pack(rotation, -rotation @ center)
    moved = P3PSolver().retract(parameters, np.array([[0.1, -0.2, 0.3, 0.0, 0.0, 0.0]]))
    assert errors(moved, rotation, center)[0] > 0.1
    rotations = PoseParameters.rotations(moved)
    centers = -np.squeeze(
        np.swapaxes(rotations, -1, -2) @ PoseParameters.translations(moved)[..., None],
        -1,
    )
    np.testing.assert_allclose(centers, center[np.newaxis])


@pytest.mark.parametrize("is_planar", [False, True])
def test_consensus_rejects_outliers(is_planar: bool) -> None:
    rotation, center, rays, points = scene(5, count=300, is_planar=is_planar)
    generator = np.random.default_rng(6)
    observed, is_outlier = replace_with_outliers(
        add_noise(rays, SIGMA, generator), 0.4, generator
    )
    result = SACRunner(
        solver=P3PSolver(),
        residual_calculator=ReprojectionAngleResidualCalculator(),
        evaluator=MagsacEvaluatorParameters(threshold=3 * SIGMA),
        seed=0,
    ).run(PointRays(observed, points))
    assert errors(result.model.parameters[np.newaxis], rotation, center)[0] < 0.1
    assert rotation_errors(result.model.rotation_matrix, rotation) < 3e-3
    assert np.mean(result.is_inlier[np.logical_not(is_outlier)]) > 0.95
    assert np.mean(result.is_inlier[is_outlier]) < 0.05


def narrow_scene(
    seed: int, half_angle: float, depth: float, spread: float
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array]:
    # Points within a cone about the optical axis, at depths depth +- spread.
    generator = np.random.default_rng(seed)
    rotation = random_rotation(generator)
    center = generator.normal(size=3)
    count = 300
    offsets = generator.uniform(-1.0, 1.0, (count, 2)) * math.tan(half_angle)
    depths = generator.uniform(depth - spread, depth + spread, (count, 1))
    camera_points = np.concatenate([offsets, np.ones((count, 1))], axis=1) * depths
    points = camera_points @ rotation + center
    return rotation, center, unit(camera_points), points


def minimal_errors(
    solver: P3PSolver,
    rotation: Float64Array,
    center: Float64Array,
    rows: Float64Array,
    seed: int,
) -> Float64Array:
    # The smallest relative pose error of each of 100 samples.
    generator = np.random.default_rng(seed)
    samples = np.stack(
        [rows[generator.choice(len(rows), 3, replace=False)] for _ in range(100)]
    )
    scale = float(np.max(np.linalg.norm(rows[:, 3:] - center, axis=-1)))
    best: list[float] = []
    for index in range(len(samples)):
        poses = solver.solve_minimal(samples[index : index + 1])
        rotations = PoseParameters.rotations(poses)
        translations = PoseParameters.translations(poses)
        centers = -np.squeeze(
            np.swapaxes(rotations, -1, -2) @ translations[..., None], -1
        )
        errors = (
            rotation_errors(rotations, rotation)
            + np.linalg.norm(centers - center, axis=-1) / scale
        )
        best.append(float(np.min(errors, initial=np.inf)))
    return np.array(best)


@pytest.mark.parametrize(
    ("half_angle", "depth", "spread"),
    [(0.6, 10.0, 5.0), (np.radians(0.5), 10.0, 5.0), (0.3, 1000.0, 1.0)],
    ids=["generic", "narrow", "far"],
)
def test_lambda_twist_is_precise_in_hard_scenes(
    half_angle: float, depth: float, spread: float
) -> None:
    rotation, center, rays, points = narrow_scene(7, half_angle, depth, spread)
    rows = PointRays(rays, points).rows
    errors = minimal_errors(P3PSolver(), rotation, center, rows, seed=8)
    assert np.max(errors) < 1e-8


@pytest.mark.parametrize("method", list(P3PMethod))
def test_each_method_recovers_generic_poses(method: P3PMethod) -> None:
    rotation, center, rays, points = narrow_scene(9, 0.6, 10.0, 5.0)
    rows = PointRays(rays, points).rows
    errors = minimal_errors(P3PSolver(method=method), rotation, center, rows, seed=10)
    assert np.max(errors) < 1e-6


@pytest.mark.parametrize("method", list(P3PMethod))
def test_symmetric_triangle_with_vanishing_leading_coefficients(
    method: P3PMethod,
) -> None:
    # An equilateral triangle centered on the optical axis makes every cosine and
    # every side equal, so both end coefficients of the cubic and of the quartic
    # vanish or coincide.
    angles = 2.0 * np.pi * np.arange(3) / 3.0
    points = np.stack([np.cos(angles), np.sin(angles), np.full(3, 4.0)], axis=-1)
    rows = PointRays(unit(points), points).rows[np.newaxis]
    poses = P3PSolver(method=method).solve_minimal(rows)
    errors = rotation_errors(
        PoseParameters.rotations(poses), np.eye(3)
    ) + np.linalg.norm(PoseParameters.translations(poses), axis=-1)
    assert np.min(errors) < 1e-9


def test_depth_iterations_are_validated() -> None:
    with pytest.raises(ValueError, match="depth iterations"):
        _ = P3PSolver(depth_iterations=-1)
    rotation, center, rays, points = narrow_scene(11, 0.6, 10.0, 5.0)
    rows = PointRays(rays, points).rows
    errors = minimal_errors(
        P3PSolver(depth_iterations=0), rotation, center, rows, seed=12
    )
    assert np.median(errors) < 1e-9


@pytest.mark.parametrize("method", list(P3PMethod))
def test_consensus_with_each_method(method: P3PMethod) -> None:
    rotation, center, rays, points = scene(13, count=300)
    generator = np.random.default_rng(14)
    observed, is_outlier = replace_with_outliers(
        add_noise(rays, SIGMA, generator), 0.4, generator
    )
    result = SACRunner(
        solver=P3PSolver(method=method),
        residual_calculator=ReprojectionAngleResidualCalculator(),
        evaluator=MagsacEvaluatorParameters(threshold=3 * SIGMA),
        seed=0,
    ).run(PointRays(observed, points))
    assert errors(result.model.parameters[np.newaxis], rotation, center)[0] < 0.1
    assert np.mean(result.is_inlier[np.logical_not(is_outlier)]) > 0.95
    assert np.mean(result.is_inlier[is_outlier]) < 0.05


@pytest.mark.parametrize("offset", [0.0, 4e6])
def test_points_on_a_line_determine_no_pose(offset: float) -> None:
    # The camera could turn about the line without changing any ray.
    distances = np.linspace(-3.0, 3.0, 20)[:, np.newaxis]
    points = np.array([0.0, 0.0, 6.0]) + distances * np.array([1.0, 0.3, 0.2])
    rows = PointRays(unit(points), points + offset).rows
    assert P3PSolver().solve_weighted(rows, np.ones(20)) is None
    # One point off the line fixes the pose, unless it has no weight.
    points[-1, 1] += 2.0
    rows = PointRays(unit(points), points + offset).rows
    parameters = P3PSolver().solve_weighted(rows, np.ones(20))
    assert parameters is not None
    np.testing.assert_allclose(
        PoseParameters.rotations(parameters), np.eye(3), atol=1e-6
    )
    weights = np.ones(20)
    weights[-1] = 0.0
    assert P3PSolver().solve_weighted(rows, weights) is None
