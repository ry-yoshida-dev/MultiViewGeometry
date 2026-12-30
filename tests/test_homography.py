import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pytest
from array_type import Float64Array
from rotation import RotationVector
from sample_consensus import MagsacEvaluatorParameters, SACRunner

from multi_view_geometry import (
    HomographyDecompositionMethod,
    HomographyDistance,
    HomographyPoseExtractor,
    HomographyResidualCalculator,
    HomographySolver,
    PlanarPose,
    Pose,
    RayHomography,
    RayPairs,
)
from multi_view_geometry.homography import HomographyAlgebra
from multi_view_geometry.linear_algebra import LinearAlgebra

from .conftest import add_noise, replace_with_outliers, rotation_errors, unit

SIGMA = 1.0 / 500.0


class SceneKind(Enum):
    GENERIC = "generic"
    FRONTO_PARALLEL = "fronto_parallel"
    OBLIQUE = "oblique"
    WIDE_ANGLE = "wide_angle"
    PURE_ROTATION = "pure_rotation"


@dataclass(frozen=True)
class PlanarScene:
    """Points on the plane ``n . X = 1`` seen by two cameras, ``X -> R X + t``."""

    rotation: Float64Array
    translation: Float64Array
    normal: Float64Array
    points: Float64Array

    @property
    def matrix(self) -> Float64Array:
        matrix = self.rotation + np.outer(self.translation, self.normal)
        return matrix / np.linalg.norm(matrix)

    @property
    def first_rays(self) -> Float64Array:
        return unit(self.points)

    @property
    def second_rays(self) -> Float64Array:
        return unit(self.points @ self.rotation.T + self.translation)

    @property
    def rows(self) -> Float64Array:
        return RayPairs(self.first_rays, self.second_rays).rows


def rotation_about(
    generator: np.random.Generator, low: float, high: float
) -> Float64Array:
    return np.asarray(
        RotationVector.from_axis_angle(
            axis=generator.normal(size=3), angle=generator.uniform(low, high)
        ).rotation_matrix,
        np.float64,
    )


def planar_scene(seed: int, kind: SceneKind, count: int = 60) -> PlanarScene:
    generator = np.random.default_rng(seed)
    rotation = rotation_about(generator, 0.05, 0.5)
    translation = generator.normal(scale=0.3, size=3)
    match kind:
        case SceneKind.GENERIC:
            normal = unit(
                np.array([0.3, -0.2, 1.0]) + generator.normal(scale=0.1, size=3)
            )
        case SceneKind.FRONTO_PARALLEL:
            normal = unit(
                np.array([0.0, 0.0, 1.0]) + generator.normal(scale=1e-4, size=3)
            )
        case SceneKind.OBLIQUE:
            # The plane is seen at about 80 degrees from its normal.
            normal = unit(np.array([math.tan(math.radians(80.0)), 0.0, 1.0]))
        case SceneKind.WIDE_ANGLE:
            normal = np.array([0.0, 1.0, 0.0])
        case SceneKind.PURE_ROTATION:
            normal = unit(generator.normal(size=3))
            translation = np.zeros(3)
    if kind is SceneKind.PURE_ROTATION:
        points = unit(generator.normal(size=(count, 3))) * generator.uniform(
            1.0, 10.0, (count, 1)
        )
    elif kind is SceneKind.WIDE_ANGLE:
        # A ground plane one unit below a fisheye camera, seen up to 80 degrees
        # above the horizon behind it as well as ahead.
        horizontal = generator.uniform(-6.0, 6.0, (count, 2))
        points = np.stack([horizontal[:, 0], np.ones(count), horizontal[:, 1]], axis=-1)
    else:
        # Rays within about 45 degrees of the optical axis, extended to the plane.
        directions = unit(
            np.concatenate(
                [generator.uniform(-1.0, 1.0, (count, 2)), np.ones((count, 1))], -1
            )
        )
        if kind is SceneKind.OBLIQUE:
            directions = unit(directions + np.array([0.9, 0.0, 0.0]))
        points = directions / (directions @ normal)[:, np.newaxis]
    return PlanarScene(rotation, translation, normal, points)


def matrix_error(estimates: Float64Array, truth: Float64Array) -> Float64Array:
    flat = estimates.reshape(-1, 9)
    flat = flat / np.linalg.norm(flat, axis=-1, keepdims=True)
    errors: Float64Array = np.linalg.norm(flat - truth.ravel(), axis=-1)
    return errors


def minimal_samples(rows: Float64Array, count: int, seed: int) -> Float64Array:
    generator = np.random.default_rng(seed)
    return np.stack(
        [rows[generator.choice(len(rows), 4, replace=False)] for _ in range(count)]
    )


@pytest.mark.parametrize("kind", list(SceneKind))
@pytest.mark.parametrize("seed", range(3))
def test_four_points_give_the_exact_homography(kind: SceneKind, seed: int) -> None:
    scene = planar_scene(seed, kind)
    solver = HomographySolver()
    samples = minimal_samples(scene.rows, 50, seed)
    samples = samples[solver.screen_samples(samples)]
    matrices = solver.solve_minimal(samples)
    assert len(matrices) == len(samples) > 40
    errors = matrix_error(matrices, scene.matrix)
    assert np.median(errors) < 1e-14
    assert np.max(errors) < 1e-10


def test_wide_angle_scene_has_rays_beyond_90_degrees() -> None:
    scene = planar_scene(0, SceneKind.WIDE_ANGLE)
    assert np.min(scene.first_rays[:, 2]) < -0.5
    assert np.max(scene.first_rays[:, 2]) > 0.5


def test_minimal_solutions_map_every_sample_ray_forward() -> None:
    scene = planar_scene(1, SceneKind.WIDE_ANGLE)
    samples = minimal_samples(scene.rows, 20, 1)
    matrices = HomographySolver().solve_minimal(samples).reshape(-1, 3, 3)
    mapped = samples[..., :3] @ np.swapaxes(matrices, -1, -2)
    assert np.all(np.sum(mapped * samples[..., 3:], axis=-1) > 0.0)


def test_a_sample_with_a_ray_mapped_backward_gives_no_solution() -> None:
    scene = planar_scene(2, SceneKind.GENERIC)
    samples = minimal_samples(scene.rows, 10, 2)
    samples[:, 0, 3:] *= -1.0
    assert len(HomographySolver().solve_minimal(samples)) == 0


def test_degenerate_samples_are_screened_out() -> None:
    scene = planar_scene(3, SceneKind.GENERIC)
    solver = HomographySolver()
    samples = minimal_samples(scene.rows, 4, 3)
    # Three collinear image points in the first view, then in the second view.
    samples[0, 2, :3] = unit(samples[0, 0, :3] + samples[0, 1, :3])
    samples[1, 3, 3:] = unit(2.0 * samples[1, 0, 3:] - samples[1, 2, 3:])
    # Two coincident rays.
    samples[2, 1] = samples[2, 0]
    assert solver.screen_samples(samples).tolist() == [False, False, False, True]


def test_screening_does_not_depend_on_the_field_of_view() -> None:
    generator = np.random.default_rng(4)
    rotation = rotation_about(generator, 0.1, 0.3)
    spreads: list[float] = []
    for width in (1.0, 1e-3):
        image = generator.uniform(-width, width, (4, 2))
        first = unit(np.concatenate([image, np.ones((4, 1))], axis=-1))
        samples = np.concatenate([first, first @ rotation.T], axis=-1)[np.newaxis]
        spreads.append(float(np.min(HomographyAlgebra.spreads(samples[..., :3]))))
        assert HomographySolver().screen_samples(samples)[0]
    assert spreads[1] == pytest.approx(spreads[0], rel=0.5)


@pytest.mark.parametrize("kind", list(SceneKind))
def test_linear_solution_is_exact_without_noise(kind: SceneKind) -> None:
    scene = planar_scene(5, kind)
    solver = HomographySolver()
    matrices = solver.linear_matrices(scene.rows[np.newaxis], np.ones((1, 60)))
    assert matrix_error(matrices, scene.matrix)[0] < 1e-13


def test_linear_solution_is_conditioned_for_a_narrow_field_of_view() -> None:
    generator = np.random.default_rng(6)
    rotation = rotation_about(generator, 0.001, 0.002)
    normal = unit(np.array([0.1, -0.2, 1.0]))
    image = generator.uniform(-1e-3, 1e-3, (40, 2))
    directions = unit(np.concatenate([image, np.ones((40, 1))], axis=-1))
    points = directions / (directions @ normal)[:, np.newaxis]
    scene = PlanarScene(rotation, np.array([1e-3, 0.0, 0.0]), normal, points)
    rows = RayPairs(
        add_noise(scene.first_rays, 1e-7, generator),
        add_noise(scene.second_rays, 1e-7, generator),
    ).rows
    linear = HomographySolver().linear_matrices(rows[np.newaxis], np.ones((1, 40)))
    distances = HomographyResidualCalculator().calculate(linear, rows)
    assert np.median(distances) < 3e-7


@pytest.mark.parametrize("distance", list(HomographyDistance))
def test_distances_vanish_for_the_true_homography(
    distance: HomographyDistance,
) -> None:
    scene = planar_scene(7, SceneKind.WIDE_ANGLE)
    distances = HomographyResidualCalculator(distance).calculate(
        scene.matrix.reshape(1, 9), scene.rows
    )
    assert distances.shape == (1, 60)
    assert np.max(distances) < 1e-14


def test_transfer_distance_is_the_exact_angle() -> None:
    generator = np.random.default_rng(8)
    first = unit(generator.normal(size=(20, 3)))
    angles = generator.uniform(0.0, 3.0, 20)
    axes = unit(np.cross(first, generator.normal(size=(20, 3))))
    second = np.cos(angles)[:, np.newaxis] * first + np.sin(angles)[:, np.newaxis] * (
        np.cross(axes, first)
    )
    distances = HomographyResidualCalculator(HomographyDistance.TRANSFER).calculate(
        np.eye(3).reshape(1, 9), RayPairs(first, second).rows
    )
    np.testing.assert_allclose(distances[0, :], angles, atol=1e-12)


def test_sampson_distance_halves_the_variance_of_a_rotation() -> None:
    # Noise on the second ray only: the error is shared by both rays, so the
    # Sampson distance of a rotation is the transfer angle over sqrt(2).
    generator = np.random.default_rng(9)
    first = unit(generator.normal(size=(50, 3)))
    second = add_noise(first, 1e-4, generator)
    rows = RayPairs(first, second).rows
    identity = np.eye(3).reshape(1, 9)
    sampson = HomographyResidualCalculator(HomographyDistance.SAMPSON).calculate(
        identity, rows
    )
    transfer = HomographyResidualCalculator(HomographyDistance.TRANSFER).calculate(
        identity, rows
    )
    np.testing.assert_allclose(sampson, transfer / math.sqrt(2.0), rtol=1e-6)


@pytest.mark.parametrize("kind", [SceneKind.GENERIC, SceneKind.WIDE_ANGLE])
def test_sampson_distance_has_two_degrees_of_freedom(kind: SceneKind) -> None:
    # Under isotropic noise s on every ray, the squared distance averages 2 s^2.
    scene = planar_scene(10, kind, count=4000)
    generator = np.random.default_rng(10)
    sigma = 1e-4
    rows = RayPairs(
        add_noise(scene.first_rays, sigma, generator),
        add_noise(scene.second_rays, sigma, generator),
    ).rows
    distances = HomographyResidualCalculator().calculate(
        scene.matrix.reshape(1, 9), rows
    )
    # add_noise draws three components, of which two lie in the tangent plane.
    assert np.mean(distances**2) / sigma**2 == pytest.approx(2.0, rel=0.06)


@pytest.mark.parametrize("distance", list(HomographyDistance))
def test_rays_mapped_backward_get_large_distances(
    distance: HomographyDistance,
) -> None:
    generator = np.random.default_rng(11)
    first = unit(generator.normal(size=(10, 3)))
    second = -add_noise(first, 1e-3, generator)
    second[0] = -first[0]
    distances = HomographyResidualCalculator(distance).calculate(
        np.eye(3).reshape(1, 9), RayPairs(first, second).rows
    )
    # Exactly opposite: pi for the transfer angle, undefined and infinite for the
    # whitened one.
    assert distances[0, 0] >= np.pi - 1e-12
    assert np.all(distances[0, 1:] > 2.0)


def test_residuals_of_several_homographies_are_batched() -> None:
    scene = planar_scene(12, SceneKind.GENERIC)
    generator = np.random.default_rng(12)
    matrices = scene.matrix + generator.normal(scale=0.01, size=(5, 3, 3))
    for distance in HomographyDistance:
        calculator = HomographyResidualCalculator(distance)
        solver = HomographySolver(distance=distance)
        batched = calculator.calculate(matrices.reshape(5, 9), scene.rows)
        vectors = solver.refinement_residuals(matrices.reshape(5, 9), scene.rows)
        for index in range(5):
            single = calculator.calculate(
                matrices[index : index + 1].reshape(1, 9), scene.rows
            )
            np.testing.assert_allclose(batched[index, :], single[0, :], rtol=1e-12)
        norms = np.linalg.norm(vectors, axis=-1)
        if distance is HomographyDistance.SAMPSON:
            np.testing.assert_allclose(norms, batched, rtol=1e-10)
        else:
            np.testing.assert_allclose(norms, 2.0 * np.sin(batched / 2.0), rtol=1e-10)


def test_tangents_are_orthonormal_and_normal_to_the_homography() -> None:
    scene = planar_scene(13, SceneKind.GENERIC)
    parameters = scene.matrix.ravel()
    tangents = HomographyAlgebra.tangents(parameters).reshape(8, 9)
    np.testing.assert_allclose(tangents @ tangents.T, np.eye(8), atol=1e-15)
    np.testing.assert_allclose(tangents @ parameters, 0.0, atol=1e-15)
    moved = HomographySolver().retract(parameters, np.full((2, 8), 0.1))
    np.testing.assert_allclose(np.linalg.norm(moved, axis=-1), 1.0)


@pytest.mark.parametrize("distance", list(HomographyDistance))
@pytest.mark.parametrize("kind", [SceneKind.GENERIC, SceneKind.WIDE_ANGLE])
def test_consensus_recovers_the_homography_with_outliers(
    distance: HomographyDistance, kind: SceneKind
) -> None:
    scene = planar_scene(14, kind, count=200)
    generator = np.random.default_rng(14)
    second, is_outlier = replace_with_outliers(
        add_noise(scene.second_rays, SIGMA, generator), 0.4, generator
    )
    # The transfer angle carries the noise of both rays.
    inflation = np.sqrt(2.0) if distance is HomographyDistance.TRANSFER else 1.0
    threshold = 3.0 * SIGMA * inflation
    result = SACRunner(
        solver=HomographySolver(distance=distance),
        residual_calculator=HomographyResidualCalculator(distance),
        evaluator=MagsacEvaluatorParameters(threshold=threshold),
        seed=0,
    ).run(RayPairs(add_noise(scene.first_rays, SIGMA, generator), second))
    assert matrix_error(result.model.matrix, scene.matrix)[0] < 0.01
    assert np.mean(result.is_inlier[~is_outlier]) > 0.95
    assert np.mean(result.is_inlier[is_outlier]) < 0.05


def test_weighted_solution_refines_noisy_rows() -> None:
    scene = planar_scene(15, SceneKind.GENERIC, count=300)
    generator = np.random.default_rng(15)
    rows = RayPairs(
        add_noise(scene.first_rays, SIGMA, generator),
        add_noise(scene.second_rays, SIGMA, generator),
    ).rows
    weights = np.ones(len(rows))
    solver = HomographySolver()
    linear = solver.linear_matrices(rows[np.newaxis], weights[np.newaxis])[0, :]
    refined = solver.solve_weighted(rows, weights)
    assert refined is not None
    calculator = HomographyResidualCalculator()
    linear_cost = np.sum(calculator.calculate(linear[np.newaxis], rows) ** 2)
    refined_cost = np.sum(calculator.calculate(refined[np.newaxis], rows) ** 2)
    assert refined_cost <= linear_cost
    assert matrix_error(refined, scene.matrix)[0] < 2e-3
    assert solver.solve_weighted(rows[:3], np.ones(3)) is None


def pose_errors(
    candidates: tuple[Float64Array, Float64Array, Float64Array], scene: PlanarScene
) -> Float64Array:
    rotations, translations, normals = candidates
    errors: Float64Array = (
        rotation_errors(rotations, scene.rotation)
        + np.linalg.norm(translations - scene.translation, axis=-1)
        + np.linalg.norm(normals - scene.normal, axis=-1)
    )
    return errors


PLANAR_KINDS = [
    SceneKind.GENERIC,
    SceneKind.FRONTO_PARALLEL,
    SceneKind.OBLIQUE,
    SceneKind.WIDE_ANGLE,
]


@pytest.mark.parametrize("method", list(HomographyDecompositionMethod))
@pytest.mark.parametrize("kind", PLANAR_KINDS)
@pytest.mark.parametrize("seed", range(3))
def test_decomposition_contains_the_true_pose(
    method: HomographyDecompositionMethod, kind: SceneKind, seed: int
) -> None:
    scene = planar_scene(seed, kind)
    extractor = HomographyPoseExtractor(method=method)
    homography = RayHomography(scene.matrix)
    candidates = extractor.candidates(homography)
    rotations = candidates.rotations[0, :, :, :]
    np.testing.assert_allclose(
        np.swapaxes(rotations, -1, -2) @ rotations,
        np.broadcast_to(np.eye(3), (4, 3, 3)),
        atol=1e-12,
    )
    np.testing.assert_allclose(LinearAlgebra.determinants(rotations), 1.0, atol=1e-12)
    # The middle singular value is the median of the three.
    middle = float(np.median(np.linalg.svd(scene.matrix, compute_uv=False)))
    scaled = scene.matrix / middle
    reconstructed = rotations + (
        candidates.translations[0, :, :, np.newaxis]
        * candidates.normals[0, :, np.newaxis]
    )
    np.testing.assert_allclose(
        reconstructed, np.broadcast_to(scaled, (4, 3, 3)), atol=1e-12
    )
    errors = pose_errors(
        (rotations, candidates.translations[0], candidates.normals[0]), scene
    )
    tolerance = 1e-10 if method is HomographyDecompositionMethod.FAUGERAS else 1e-6
    assert np.min(errors) < tolerance


@pytest.mark.parametrize("method", list(HomographyDecompositionMethod))
@pytest.mark.parametrize("kind", PLANAR_KINDS)
def test_visible_poses_include_the_true_one(
    method: HomographyDecompositionMethod, kind: SceneKind
) -> None:
    scene = planar_scene(16, kind)
    poses = HomographyPoseExtractor(method=method).poses(
        RayHomography(scene.matrix), RayPairs(scene.first_rays, scene.second_rays)
    )
    assert 1 <= len(poses) <= 2
    assert all(pose.visible_count == 60 for pose in poses)
    errors = [
        pose_errors(
            (
                pose.pose.rotation_matrix[np.newaxis],
                pose.pose.translation[np.newaxis],
                np.asarray(pose.normal)[np.newaxis],
            ),
            scene,
        )[0]
        for pose in poses
    ]
    assert min(errors) < 1e-6
    assert not any(pose.is_pure_rotation for pose in poses)


def test_plane_between_the_cameras_is_split_by_faugeras_only() -> None:
    generator = np.random.default_rng(17)
    rotation = rotation_about(generator, 0.1, 0.3)
    normal = np.array([0.0, 0.0, 1.0])
    # The second camera sits beyond the plane z = 1, looking back through it.
    center = np.array([0.2, -0.1, 2.0])
    scene = PlanarScene(
        rotation,
        -rotation @ center,
        normal,
        np.concatenate([generator.uniform(-0.5, 0.5, (30, 2)), np.ones((30, 1))], -1),
    )
    homography = RayHomography(scene.matrix)
    assert np.linalg.det(homography.matrix) < 0.0
    pairs = RayPairs(scene.first_rays, scene.second_rays)
    poses = HomographyPoseExtractor().poses(homography, pairs)
    assert (
        min(
            rotation_errors(p.pose.rotation_matrix[np.newaxis], rotation)[0]
            for p in poses
        )
        < 1e-10
    )
    malis = HomographyPoseExtractor(method=HomographyDecompositionMethod.MALIS_VARGAS)
    assert malis.poses(homography, pairs) == ()


def test_pure_rotation_is_detected() -> None:
    scene = planar_scene(18, SceneKind.PURE_ROTATION)
    homography = RayHomography(scene.matrix)
    assert homography.baseline_ratio < 1e-14
    assert homography.is_pure_rotation()
    poses = HomographyPoseExtractor().poses(
        homography, RayPairs(scene.first_rays, scene.second_rays)
    )
    assert len(poses) == 1
    assert poses[0].is_pure_rotation
    assert poses[0].normal is None
    assert poses[0].visible_count == 60
    np.testing.assert_allclose(poses[0].pose.translation, 0.0)
    assert (
        rotation_errors(poses[0].pose.rotation_matrix[np.newaxis], scene.rotation)[0]
        < 1e-14
    )


@pytest.mark.parametrize("kind", PLANAR_KINDS)
def test_baseline_ratio_is_the_translation_over_the_plane_distance(
    kind: SceneKind,
) -> None:
    scene = planar_scene(19, kind)
    homography = RayHomography(scene.matrix)
    assert homography.baseline_ratio == pytest.approx(
        float(np.linalg.norm(scene.translation)), rel=1e-12
    )
    assert not homography.is_pure_rotation()
    assert homography.is_pure_rotation(tolerance=1.0)


def test_ray_homography_transfers_and_inverts() -> None:
    scene = planar_scene(20, SceneKind.GENERIC)
    homography = RayHomography(3.0 * scene.matrix)
    np.testing.assert_allclose(homography.matrix, scene.matrix, atol=1e-15)
    np.testing.assert_allclose(
        homography.transfer(scene.points), scene.second_rays, atol=1e-14
    )
    np.testing.assert_allclose(
        homography.inverse.transfer(scene.second_rays), scene.first_rays, atol=1e-14
    )
    np.testing.assert_allclose(
        RayHomography.from_parameters(homography.parameters).matrix,
        homography.matrix,
    )
    values = homography.singular_values
    assert values[1] == 1.0 and values[0] >= 1.0 >= values[2]
    model = HomographySolver().to_model(homography.parameters)
    np.testing.assert_allclose(model.matrix, homography.matrix)


@pytest.mark.parametrize(
    "matrix",
    [np.eye(2), np.full((3, 3), np.nan), np.ones((3, 3))],
)
def test_invalid_matrices_are_rejected(matrix: Float64Array) -> None:
    with pytest.raises(ValueError):
        _ = RayHomography(matrix)


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        _ = HomographyPoseExtractor(rotation_tolerance=-1.0)
    with pytest.raises(ValueError):
        _ = RayHomography(np.eye(3)).is_pure_rotation(tolerance=np.inf)
    pose = Pose.from_parameters(np.concatenate([np.eye(3).ravel(), np.zeros(3)]))
    with pytest.raises(ValueError):
        _ = PlanarPose(pose=pose, normal=np.array([1.0, 1.0, 0.0]), visible_count=1)
    with pytest.raises(ValueError):
        _ = PlanarPose(pose=pose, normal=np.ones(2), visible_count=1)
    with pytest.raises(ValueError):
        _ = PlanarPose(pose=pose, normal=None, visible_count=-1)


def test_degenerate_rows_determine_no_homography() -> None:
    scene = planar_scene(16, SceneKind.GENERIC, count=30)
    rows = RayPairs(scene.first_rays, scene.second_rays).rows
    solver = HomographySolver()
    assert solver.solve_weighted(rows, np.ones(30)) is not None
    # Three distinct pairs, however often each is repeated.
    assert solver.solve_weighted(rows[np.arange(30) % 3], np.ones(30)) is None
    # Every first ray but one in a plane: image points on a line.
    first = np.column_stack(
        [np.linspace(-0.5, 0.5, 30), np.linspace(0.1, 0.3, 30), np.ones(30)]
    )
    first[0, 1] += 0.4
    first = unit(first)
    second = unit(first @ scene.matrix.T)
    collinear = RayPairs(first, second).rows
    assert solver.solve_weighted(collinear, np.ones(30)) is None
