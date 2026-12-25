import functools
import math
from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import (
    AutomaticLinearSystemSolver,
    GlobalPositioningMethod,
    GlobalPositioningParameters,
    GlobalPositions,
    ObservationRays,
    RelativeDirections,
    RobustKernel,
)
from multi_view_geometry.global_positioning import (
    DirectionGraph,
    DirectionResidual,
    DirectionSolver,
    DirectionSpread,
    JointGlobalPositioner,
    PositionGauge,
    TranslationAveragingGlobalPositioner,
)

from .conftest import add_noise, replace_with_outliers, unit
from .multi_view_scenes import PositioningScene, positioning_scene, similarity_errors


def _inputs(
    scene: PositioningScene,
    generator: np.random.Generator,
    ray_noise: float = 0.0,
    direction_noise: float = 0.0,
) -> tuple[ObservationRays, RelativeDirections]:
    rays = scene.rays
    if ray_noise > 0.0:
        rays = add_noise(rays, ray_noise, generator)
    observations = ObservationRays(
        scene.camera_indices,
        scene.point_indices,
        rays,
        len(scene.centers),
        len(scene.points),
    )
    pairs = scene.pairs(generator)
    directions = scene.directions(pairs)
    if direction_noise > 0.0:
        directions = add_noise(directions, direction_noise, generator)
    return (observations, RelativeDirections(pairs, directions, len(scene.centers)))


def _position(
    method: GlobalPositioningMethod,
    observations: ObservationRays,
    directions: RelativeDirections,
    parameters: GlobalPositioningParameters | None = None,
) -> GlobalPositions:
    return method.build(parameters).position(observations, directions)


@pytest.mark.parametrize("method", list(GlobalPositioningMethod))
def test_noise_free_scenes_are_recovered_exactly(
    method: GlobalPositioningMethod,
) -> None:
    generator = np.random.default_rng(0)
    scene = positioning_scene(40, 600, generator)
    result = _position(method, *_inputs(scene, generator))
    assert result.is_converged
    assert np.max(similarity_errors(result.centers, scene.centers)) < 1e-8
    assert np.all(result.is_camera_determined)
    assert np.all(result.is_point_determined)
    # The points follow the centers into their gauge.
    combined = np.concatenate([result.centers, result.points])
    truth = np.concatenate([scene.centers, scene.points])
    assert np.max(similarity_errors(combined, truth)) < 1e-7


@pytest.mark.parametrize("method", list(GlobalPositioningMethod))
def test_the_gauge_centers_and_scales_the_cameras(
    method: GlobalPositioningMethod,
) -> None:
    generator = np.random.default_rng(1)
    scene = positioning_scene(30, 400, generator)
    result = _position(method, *_inputs(scene, generator))
    np.testing.assert_allclose(result.centers.mean(axis=0), 0.0, atol=1e-12)
    assert math.isclose(
        float(np.mean(np.sum(result.centers**2, axis=1))), 1.0, rel_tol=1e-12
    )


@pytest.mark.parametrize("method", list(GlobalPositioningMethod))
def test_noisy_scenes_are_positioned_to_the_noise_level(
    method: GlobalPositioningMethod,
) -> None:
    generator = np.random.default_rng(2)
    scene = positioning_scene(60, 1500, generator)
    observations, directions = _inputs(scene, generator, 1.0 / 500.0, 1.0 / 100.0)
    result = _position(method, observations, directions)
    errors = similarity_errors(result.centers, scene.centers)
    limit = 0.01 if method is GlobalPositioningMethod.JOINT else 0.05
    assert np.median(errors) < limit


def test_joint_positioning_rejects_outlier_rays() -> None:
    generator = np.random.default_rng(3)
    scene = positioning_scene(50, 1500, generator, track_length=6)
    rays, _ = replace_with_outliers(scene.rays, 0.1, generator)
    observations = ObservationRays(
        scene.camera_indices,
        scene.point_indices,
        add_noise(rays, 1e-3, generator),
        50,
        1500,
    )
    result = GlobalPositioningMethod.JOINT.build().position(observations)
    assert np.median(similarity_errors(result.centers, scene.centers)) < 0.01


def test_bata_rejects_outlier_directions_better_than_lud() -> None:
    generator = np.random.default_rng(4)
    scene = positioning_scene(80, 10, generator)
    pairs = scene.pairs(generator, degree=12)
    directions, _ = replace_with_outliers(scene.directions(pairs), 0.2, generator)
    measured = RelativeDirections(pairs, add_noise(directions, 5e-3, generator), 80)
    errors = {
        method: np.median(
            similarity_errors(
                method.build().position(directions=measured).centers, scene.centers
            )
        )
        for method in (GlobalPositioningMethod.BATA, GlobalPositioningMethod.LUD)
    }
    assert errors[GlobalPositioningMethod.BATA] < 0.02
    assert errors[GlobalPositioningMethod.LUD] > errors[GlobalPositioningMethod.BATA]


def test_collinear_cameras_need_the_points() -> None:
    generator = np.random.default_rng(5)
    scene = positioning_scene(20, 400, generator, is_collinear=True)
    observations, directions = _inputs(scene, generator)
    joint = _position(GlobalPositioningMethod.JOINT, observations, directions)
    assert np.all(joint.is_camera_determined)
    assert np.max(similarity_errors(joint.centers, scene.centers)) < 1e-8
    for method in (GlobalPositioningMethod.BATA, GlobalPositioningMethod.LUD):
        averaged = _position(method, observations, directions)
        assert not np.any(averaged.is_camera_determined)


def test_disconnected_groups_are_separate_components() -> None:
    generator = np.random.default_rng(6)
    first = positioning_scene(12, 200, generator)
    second = positioning_scene(10, 150, generator)
    camera_indices = np.concatenate([first.camera_indices, second.camera_indices + 12])
    point_indices = np.concatenate([first.point_indices, second.point_indices + 200])
    rays = np.concatenate([first.rays, second.rays])
    observations = ObservationRays(camera_indices, point_indices, rays, 23, 350)
    result = GlobalPositioningMethod.JOINT.build().position(observations)
    np.testing.assert_array_equal(
        result.camera_component_indices, [0] * 12 + [1] * 10 + [-1]
    )
    assert np.all(np.isnan(result.centers[22:]))
    assert not result.is_camera_determined[22]
    for members, scene in ((slice(0, 12), first), (slice(12, 22), second)):
        centers = result.centers[members]
        np.testing.assert_allclose(centers.mean(axis=0), 0.0, atol=1e-12)
        assert np.max(similarity_errors(centers, scene.centers)) < 1e-8


@pytest.mark.parametrize("method", list(GlobalPositioningMethod))
def test_short_tracks_are_not_positioned(method: GlobalPositioningMethod) -> None:
    generator = np.random.default_rng(7)
    scene = positioning_scene(20, 300, generator)
    keep = (scene.point_indices >= 10) | (np.arange(len(scene.point_indices)) % 4 < 2)
    observations = ObservationRays(
        scene.camera_indices[keep], scene.point_indices[keep], scene.rays[keep], 20, 300
    )
    pairs = scene.pairs(generator)
    directions = RelativeDirections(pairs, scene.directions(pairs), 20)
    result = _position(method, observations, directions)
    assert np.all(np.isnan(result.points[:10]))
    assert not np.any(result.is_point_determined[:10])
    assert np.all(result.is_point_determined[10:])


def test_translation_averaging_without_observations_positions_cameras_only() -> None:
    generator = np.random.default_rng(8)
    scene = positioning_scene(25, 10, generator)
    pairs = scene.pairs(generator)
    result = GlobalPositioningMethod.BATA.build().position(
        directions=RelativeDirections(pairs, scene.directions(pairs), 25)
    )
    assert result.points.shape == (0, 3)
    assert np.max(similarity_errors(result.centers, scene.centers)) < 1e-8


def test_one_direction_positions_two_cameras_without_determining_them() -> None:
    directions = RelativeDirections(np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]), 3)
    for method in (GlobalPositioningMethod.BATA, GlobalPositioningMethod.LUD):
        result = method.build().position(directions=directions)
        np.testing.assert_allclose(
            result.centers[:2], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-9
        )
        assert np.all(np.isnan(result.centers[2:]))
        assert not np.any(result.is_camera_determined)
    empty = GlobalPositioningMethod.BATA.build().position(
        directions=RelativeDirections(
            np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3)), 2
        )
    )
    assert np.all(np.isnan(empty.centers))


def test_missing_or_mismatched_inputs_are_rejected() -> None:
    directions = RelativeDirections(np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]), 2)
    observations = ObservationRays(
        np.array([0, 1]), np.array([0, 0]), np.array([[0, 0, 1.0], [0, 0, 1.0]]), 3, 1
    )
    with pytest.raises(ValueError, match="observation rays"):
        _ = GlobalPositioningMethod.JOINT.build().position(directions=directions)
    with pytest.raises(ValueError, match="relative directions"):
        _ = GlobalPositioningMethod.LUD.build().position(observations)
    with pytest.raises(ValueError, match="camera counts"):
        _ = GlobalPositioningMethod.BATA.build().position(observations, directions)
    with pytest.raises(ValueError, match="camera counts"):
        _ = GlobalPositioningMethod.JOINT.build().position(observations, directions)


def test_invalid_observations_are_rejected() -> None:
    with pytest.raises(ValueError, match="lie in"):
        _ = ObservationRays(np.array([2]), np.array([0]), np.array([[0, 0, 1.0]]), 2, 1)
    with pytest.raises(ValueError, match="entries"):
        _ = ObservationRays(
            np.array([0, 1]), np.array([0]), np.array([[0, 0, 1.0], [0, 0, 1.0]]), 2, 1
        )
    with pytest.raises(ValueError, match="zero"):
        _ = ObservationRays(np.array([0]), np.array([0]), np.zeros((1, 3)), 2, 1)
    with pytest.raises(ValueError, match="positive"):
        _ = ObservationRays(
            np.array([0]),
            np.array([0]),
            np.array([[0, 0, 1.0]]),
            2,
            1,
            weights=np.array([-1.0]),
        )
    with pytest.raises(ValueError, match="different"):
        _ = RelativeDirections(np.array([[1, 1]]), np.array([[1.0, 0.0, 0.0]]), 2)


@pytest.mark.parametrize(
    "create",
    [
        functools.partial(GlobalPositioningParameters, kernel_scale=0.0),
        functools.partial(GlobalPositioningParameters, scale_lower_bound=-1.0),
        functools.partial(GlobalPositioningParameters, function_tolerance=math.nan),
        functools.partial(GlobalPositioningParameters, initial_extent=0.0),
        functools.partial(GlobalPositioningParameters, max_iterations=-1),
        functools.partial(GlobalPositioningParameters, initialization_iterations=-1),
        functools.partial(GlobalPositioningParameters, minimum_track_length=1),
        functools.partial(GlobalPositioningParameters, minimum_spread_angle=0.0),
    ],
)
def test_invalid_parameters_are_rejected(
    create: Callable[[], GlobalPositioningParameters],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = create()


def test_unset_settings_take_the_method_defaults() -> None:
    joint = GlobalPositioningMethod.JOINT.build()
    lud = GlobalPositioningMethod.LUD.build(
        GlobalPositioningParameters(kernel=RobustKernel.HUBER, kernel_scale=0.5)
    )
    assert isinstance(joint, JointGlobalPositioner)
    assert isinstance(lud, TranslationAveragingGlobalPositioner)
    assert joint.solver.kernel is RobustKernel.HUBER
    assert joint.solver.scale_lower_bound == 1e-5
    assert lud.solver.kernel is RobustKernel.HUBER
    assert lud.solver.scale_lower_bound == 1.0
    assert GlobalPositioningMethod.BATA.default_kernel is RobustKernel.CAUCHY
    assert GlobalPositioningMethod.LUD.is_translation_averaging
    assert not GlobalPositioningMethod.JOINT.is_translation_averaging
    assert GlobalPositioningMethod.LUD.residual is DirectionResidual.LUD


def test_eliminating_points_matches_keeping_them() -> None:
    generator = np.random.default_rng(9)
    scene = positioning_scene(15, 120, generator)
    rays = add_noise(scene.rays, 1e-3, generator)
    count = len(scene.centers) + len(scene.points)
    targets = len(scene.centers) + scene.point_indices
    weights = np.ones(len(rays))
    solver = DirectionSolver(
        DirectionResidual.BATA,
        RobustKernel.HUBER,
        0.1,
        1e-5,
        200,
        1e-12,
        AutomaticLinearSystemSolver(),
    )
    start = generator.uniform(-10.0, 10.0, (count, 3))
    scales = np.ones(len(rays))
    eliminated = solver.solve(
        DirectionGraph(
            len(scene.centers), count, scene.camera_indices, targets, rays, weights
        ),
        start,
        scales,
    )
    kept = solver.solve(
        DirectionGraph(count, count, scene.camera_indices, targets, rays, weights),
        start,
        scales,
    )
    np.testing.assert_allclose(
        eliminated.positions, kept.positions, rtol=1e-6, atol=1e-6
    )
    assert math.isclose(eliminated.cost, kept.cost, rel_tol=1e-6)


def test_optimal_scales_minimize_each_residual() -> None:
    generator = np.random.default_rng(10)
    directions = unit(generator.normal(size=(50, 3)))
    differences = generator.normal(size=(50, 3))
    for residual in DirectionResidual:
        bound = residual.default_scale_lower_bound
        scales = residual.optimal_scales(directions, differences, bound)
        norms = np.linalg.norm(
            residual.residuals(directions, differences, scales), axis=1
        )
        for factor in (0.9, 1.1):
            changed = np.maximum(scales * factor, bound)
            others = np.linalg.norm(
                residual.residuals(directions, differences, changed), axis=1
            )
            assert np.all(norms <= others + 1e-12)


def test_spread_is_the_angle_between_two_directions() -> None:
    angle = 0.3
    directions = np.array([[1.0, 0.0, 0.0], [math.cos(angle), math.sin(angle), 0.0]])
    spreads = DirectionSpread.angles(np.array([0, 0]), directions, 3)
    np.testing.assert_allclose(spreads, [angle, 0.0, 0.0])
    parallel = DirectionSpread.angles(
        np.array([0, 0]), np.array([[0, 0, 1.0], [0, 0, -1.0]]), 1
    )
    np.testing.assert_allclose(parallel, [0.0], atol=1e-7)


def test_gauge_leaves_coincident_cameras_unscaled() -> None:
    centers = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    points = np.array([[2.0, 2.0, 3.0]])
    moved_centers, moved_points = PositionGauge.normalized(
        centers, points, np.array([0, 0]), np.array([0]), np.array([True, True])
    )
    np.testing.assert_allclose(moved_centers, 0.0)
    np.testing.assert_allclose(moved_points, [[1.0, 0.0, 0.0]])
