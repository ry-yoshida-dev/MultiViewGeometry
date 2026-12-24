import numpy as np
import pytest
from array_type import Float64Array
from sample_consensus import MagsacEvaluatorConfig, SACRunner

from multi_view_geometry import (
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
        evaluator_config=MagsacEvaluatorConfig(threshold=3 * SIGMA),
        seed=0,
    ).run(PointRays(observed, points))
    assert errors(result.model.parameters[np.newaxis], rotation, center)[0] < 0.1
    assert rotation_errors(result.model.rotation_matrix, rotation) < 3e-3
    assert np.mean(result.is_inlier[np.logical_not(is_outlier)]) > 0.95
    assert np.mean(result.is_inlier[is_outlier]) < 0.05
