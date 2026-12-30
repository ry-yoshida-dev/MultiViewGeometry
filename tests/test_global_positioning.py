import dataclasses
import functools
import math
import time
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import (
    AutomaticLinearSystemSolver,
    CauchyRobustKernel,
    DirectionResidual,
    GlobalPositioner,
    GlobalPositioningParameters,
    GlobalPositions,
    HuberRobustKernel,
    LinearPositionInitializer,
    MeasurementRejector,
    ObservationRays,
    PointAndCameraConstraintBuilder,
    PositioningMeasurements,
    PositionInitializationMethod,
    RandomPositionInitializer,
    RejectionScope,
    RelativeDirections,
    SoftL1RobustKernel,
    WarmStartPositionInitializer,
)
from multi_view_geometry.global_positioning import (
    BataDirectionResidualFunction,
    BlockLaplacianSolver,
    DirectionGraph,
    DirectionSolver,
    DirectionSpread,
    PositionNormalizer,
    RigidComponentFinder,
)
from multi_view_geometry.global_positioning.analysis.body_constraints import (
    BodyConstraints,
)
from multi_view_geometry.global_positioning.analysis.rigid_body_finder import (
    RigidBodyFinder,
)
from multi_view_geometry.linear_algebra import LinearAlgebra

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


Choice = tuple[PositioningMeasurements, DirectionResidual]
JOINT: Choice = (PositioningMeasurements.POINTS, DirectionResidual.BATA)
BATA: Choice = (PositioningMeasurements.CAMERAS, DirectionResidual.BATA)
LUD: Choice = (PositioningMeasurements.CAMERAS, DirectionResidual.LUD)
CHOICES: list[Choice] = [
    (measurements, residual)
    for measurements in PositioningMeasurements
    for residual in DirectionResidual
]


def _positioner(method: Choice) -> GlobalPositioner:
    return GlobalPositioner(GlobalPositioningParameters.defaults(*method))


def _position(
    method: Choice,
    observations: ObservationRays,
    directions: RelativeDirections | None = None,
) -> GlobalPositions:
    return _positioner(method).position(observations, directions)


@pytest.mark.parametrize("method", CHOICES)
def test_noise_free_scenes_are_recovered_exactly(method: Choice) -> None:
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


@pytest.mark.parametrize("method", CHOICES)
def test_the_gauge_centers_and_scales_the_cameras(method: Choice) -> None:
    generator = np.random.default_rng(1)
    scene = positioning_scene(30, 400, generator)
    result = _position(method, *_inputs(scene, generator))
    np.testing.assert_allclose(result.centers.mean(axis=0), 0.0, atol=1e-12)
    assert math.isclose(
        float(np.mean(np.sum(result.centers**2, axis=1))), 1.0, rel_tol=1e-12
    )


@pytest.mark.parametrize("method", CHOICES)
def test_noisy_scenes_are_positioned_to_the_noise_level(method: Choice) -> None:
    generator = np.random.default_rng(2)
    scene = positioning_scene(60, 1500, generator)
    observations, directions = _inputs(scene, generator, 1.0 / 500.0, 1.0 / 100.0)
    result = _position(method, observations, directions)
    errors = similarity_errors(result.centers, scene.centers)
    limit = 0.05 if method[0] is PositioningMeasurements.CAMERAS else 0.01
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
    result = GlobalPositioner().position(observations)
    assert np.median(similarity_errors(result.centers, scene.centers)) < 0.01


@pytest.mark.parametrize(("method", "limit"), [(BATA, 0.02), (LUD, 0.12)])
def test_translation_averaging_tolerates_a_fifth_of_outlier_directions(
    method: Choice, limit: float
) -> None:
    generator = np.random.default_rng(4)
    scene = positioning_scene(80, 10, generator)
    pairs = scene.pairs(generator, degree=12)
    directions, _ = replace_with_outliers(scene.directions(pairs), 0.2, generator)
    measured = RelativeDirections(pairs, add_noise(directions, 5e-3, generator), 80)
    result = _position(method, ObservationRays.empty(80), measured)
    assert np.median(similarity_errors(result.centers, scene.centers)) < limit


def test_collinear_cameras_need_the_points() -> None:
    generator = np.random.default_rng(5)
    scene = positioning_scene(20, 400, generator, is_collinear=True)
    observations, directions = _inputs(scene, generator)
    joint = _position(JOINT, observations, directions)
    assert np.all(joint.is_camera_determined)
    assert np.max(similarity_errors(joint.centers, scene.centers)) < 1e-8
    for method in (BATA, LUD):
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
    result = GlobalPositioner().position(observations)
    np.testing.assert_array_equal(
        result.camera_component_indices, [0] * 12 + [1] * 10 + [-1]
    )
    assert np.all(np.isnan(result.centers[22:]))
    assert not result.is_camera_determined[22]
    for members, scene in ((slice(0, 12), first), (slice(12, 22), second)):
        centers = result.centers[members]
        np.testing.assert_allclose(centers.mean(axis=0), 0.0, atol=1e-12)
        assert np.max(similarity_errors(centers, scene.centers)) < 1e-8


@pytest.mark.parametrize("method", CHOICES)
def test_short_tracks_are_not_positioned(method: Choice) -> None:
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
    result = _position(
        BATA,
        ObservationRays.empty(25),
        RelativeDirections(pairs, scene.directions(pairs), 25),
    )
    assert result.points.shape == (0, 3)
    assert np.max(similarity_errors(result.centers, scene.centers)) < 1e-8


def test_one_direction_positions_two_cameras_without_determining_them() -> None:
    directions = RelativeDirections(np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]), 3)
    for method in (BATA, LUD):
        result = _position(method, ObservationRays.empty(3), directions)
        np.testing.assert_allclose(
            result.centers[:2], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-9
        )
        assert np.all(np.isnan(result.centers[2:]))
        assert not np.any(result.is_camera_determined)
    empty = _position(
        BATA,
        ObservationRays.empty(2),
        RelativeDirections(np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3)), 2),
    )
    assert np.all(np.isnan(empty.centers))


def test_missing_or_mismatched_inputs_are_rejected() -> None:
    directions = RelativeDirections(np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]), 2)
    observations = ObservationRays(
        np.array([0, 1]), np.array([0, 0]), np.array([[0, 0, 1.0], [0, 0, 1.0]]), 3, 1
    )
    for method in (
        LUD,
        (PositioningMeasurements.POINTS_AND_CAMERAS, DirectionResidual.BATA),
    ):
        with pytest.raises(ValueError, match="relative directions"):
            _ = _position(method, observations)
    for method in (BATA, JOINT):
        with pytest.raises(ValueError, match="camera counts"):
            _ = _position(method, observations, directions)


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
        functools.partial(GlobalPositioningParameters, scale_lower_bound=-1.0),
        functools.partial(GlobalPositioningParameters, function_tolerance=math.nan),
        functools.partial(GlobalPositioningParameters, max_iterations=-1),
        functools.partial(GlobalPositioningParameters, minimum_track_length=1),
        functools.partial(GlobalPositioningParameters, minimum_spread_angle=0.0),
        functools.partial(LinearPositionInitializer, iterations=-1),
        functools.partial(RandomPositionInitializer, extent=0.0),
        functools.partial(PointAndCameraConstraintBuilder, balance=0.0),
        functools.partial(WarmStartPositionInitializer, np.zeros((2, 2))),
        functools.partial(WarmStartPositionInitializer, np.full((2, 3), np.nan)),
    ],
)
def test_invalid_parameters_are_rejected(create: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = create()


def test_defaults_follow_the_published_settings() -> None:
    joint = GlobalPositioningParameters()
    assert joint.kernel == HuberRobustKernel(0.1)
    assert joint.scale_lower_bound == 1e-5
    assert joint.residual is DirectionResidual.BATA
    assert GlobalPositioningParameters.defaults(*BATA).kernel == CauchyRobustKernel(0.1)
    lud = GlobalPositioningParameters.defaults(*LUD)
    assert lud.kernel == SoftL1RobustKernel(1e-3)
    assert lud.scale_lower_bound == 1.0
    assert lud.function_tolerance == 1e-5
    exact = GlobalPositioningParameters.defaults(*LUD, is_exact=True)
    assert exact.function_tolerance == 1e-8
    assert exact.rejection is None
    assert isinstance(
        GlobalPositioningParameters.defaults(
            PositioningMeasurements.POINTS_AND_CAMERAS, DirectionResidual.BATA
        ).constraints,
        PointAndCameraConstraintBuilder,
    )
    assert PositionInitializationMethod.RANDOM.build() == RandomPositionInitializer()


def test_lud_ends_at_the_same_minimum_from_either_start() -> None:
    generator = np.random.default_rng(13)
    scene = positioning_scene(150, 10, generator)
    pairs = scene.pairs(generator, 12)
    directions = add_noise(scene.directions(pairs), 0.01, generator)
    directions, _ = replace_with_outliers(directions, 0.2, generator)
    measured = RelativeDirections(pairs, directions, 150)
    base = GlobalPositioningParameters.defaults(*LUD, is_exact=True)
    results = [
        GlobalPositioner(dataclasses.replace(base, initializer=start)).position(
            ObservationRays.empty(150), measured
        )
        for start in (LinearPositionInitializer(), RandomPositionInitializer())
    ]
    assert all(result.is_converged for result in results)
    # At the default tolerance of 1e-5: costs 5.6e-6 apart, centers a median of
    # 3.0e-3 and at most 2.6e-2 apart; at 1e-8: 3.3e-8, 7.5e-5, and 2.7e-3.
    assert math.isclose(results[0].cost, results[1].cost, rel_tol=1e-6)
    distances = np.linalg.norm(results[0].centers - results[1].centers, axis=1)
    assert np.median(distances) < 5e-4
    assert np.max(distances) < 1e-2


@pytest.mark.parametrize("is_balanced", [True, False])
def test_points_and_cameras_are_balanced_as_in_glomap(is_balanced: bool) -> None:
    generator = np.random.default_rng(12)
    scene = positioning_scene(20, 300, generator)
    observations, directions = _inputs(scene, generator)
    constraints = PointAndCameraConstraintBuilder(
        is_balanced=is_balanced, balance=2.0
    ).build(observations, directions, 3)
    graph = constraints.graph
    is_direction = constraints.direction_edges
    np.testing.assert_array_equal(is_direction, np.arange(directions.count))
    point_weights = graph.weights[constraints.observation_edges]
    expected = 2.0 * directions.count / 300 if is_balanced else 1.0
    np.testing.assert_allclose(point_weights, expected)
    result = GlobalPositioner(
        GlobalPositioningParameters(
            constraints=PointAndCameraConstraintBuilder(is_balanced=is_balanced)
        )
    ).position(observations, directions)
    assert np.max(similarity_errors(result.centers, scene.centers)) < 1e-8


@pytest.mark.parametrize("method", [JOINT, BATA])
def test_residual_angles_and_scales_describe_each_measurement(method: Choice) -> None:
    generator = np.random.default_rng(13)
    scene = positioning_scene(25, 300, generator)
    observations, directions = _inputs(scene, generator, 1e-3, 1e-3)
    result = _position(method, observations, directions)
    offsets = (
        result.points[observations.point_indices]
        - result.centers[observations.camera_indices]
    )
    cosines = np.sum(offsets * observations.rays, axis=1) / np.linalg.norm(
        offsets, axis=1
    )
    np.testing.assert_allclose(
        np.cos(result.observation_residual_angles), cosines, atol=1e-9
    )
    assert np.median(result.observation_residual_angles) < 3e-3
    assert result.direction_residual_angles.shape == (directions.count,)
    if method is JOINT:
        # BATA scales are inverse distances in the frame of the result.
        np.testing.assert_allclose(
            result.observation_scales, 1.0 / np.linalg.norm(offsets, axis=1), rtol=1e-2
        )
        assert np.all(np.isnan(result.direction_scales))
    else:
        assert np.all(np.isnan(result.observation_scales))
        differences = (
            result.centers[directions.pairs[:, 1]]
            - result.centers[directions.pairs[:, 0]]
        )
        np.testing.assert_allclose(
            result.direction_scales,
            1.0 / np.linalg.norm(differences, axis=1),
            rtol=1e-2,
        )


def test_a_warm_start_at_the_solution_stays_there() -> None:
    generator = np.random.default_rng(14)
    scene = positioning_scene(30, 400, generator)
    observations, _ = _inputs(scene, generator, 1e-3)
    reference = GlobalPositioner().position(observations)
    warm = GlobalPositioner(
        GlobalPositioningParameters(
            initializer=WarmStartPositionInitializer(reference.centers)
        )
    ).position(observations)
    assert warm.iterations <= 3
    np.testing.assert_allclose(warm.centers, reference.centers, atol=1e-4)
    with pytest.raises(ValueError, match="rows"):
        _ = GlobalPositioner(
            GlobalPositioningParameters(
                initializer=WarmStartPositionInitializer(reference.centers[:5])
            )
        ).position(observations)


def test_eliminating_points_matches_keeping_them() -> None:
    generator = np.random.default_rng(9)
    scene = positioning_scene(15, 120, generator)
    rays = add_noise(scene.rays, 1e-3, generator)
    count = len(scene.centers) + len(scene.points)
    targets = len(scene.centers) + scene.point_indices
    weights = np.ones(len(rays))
    solver = DirectionSolver(
        BataDirectionResidualFunction(),
        HuberRobustKernel(0.1),
        1e-5,
        200,
        1e-12,
        1e-10,
        True,
        AutomaticLinearSystemSolver(),
        None,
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
    for choice in DirectionResidual:
        residual = choice.build()
        bound = GlobalPositioningParameters.defaults(
            PositioningMeasurements.CAMERAS, choice
        ).scale_lower_bound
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
    moved_centers, moved_points, factors = PositionNormalizer.normalized(
        centers, points, np.array([0, 0]), np.array([0]), np.array([True, True])
    )
    np.testing.assert_allclose(moved_centers, 0.0)
    np.testing.assert_allclose(moved_points, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(factors, [1.0])


def test_the_linear_start_keeps_the_constraint_of_the_measurement_weights() -> None:
    generator = np.random.default_rng(15)
    scene = positioning_scene(30, 10, generator)
    pairs = scene.pairs(generator, degree=8)
    directions, _ = replace_with_outliers(scene.directions(pairs), 0.2, generator)
    weights = generator.uniform(0.5, 2.0, len(pairs))
    graph = DirectionGraph(30, 30, pairs[:, 0], pairs[:, 1], directions, weights)
    residual = BataDirectionResidualFunction()
    for iterations in (0, 5):
        positions, _ = LinearPositionInitializer(iterations=iterations).initialize(
            graph, residual, 1e-5
        )
        differences = positions[pairs[:, 1]] - positions[pairs[:, 0]]
        depth = float(np.sum(weights * np.sum(directions * differences, axis=1)))
        assert math.isclose(depth, float(np.sum(weights)), rel_tol=1e-9)


def test_scatter_and_accumulate_sum_over_the_measurement_ends() -> None:
    generator = np.random.default_rng(16)
    sources = generator.integers(0, 5, 40)
    targets = 5 + generator.integers(0, 7, 40)
    graph = DirectionGraph(
        5, 12, sources, targets, unit(generator.normal(size=(40, 3))), np.ones(40)
    )
    values = generator.normal(size=(40, 3, 3))
    signed = np.zeros((12, 3, 3))
    np.add.at(signed, targets, values)
    np.subtract.at(signed, sources, values)
    both = np.zeros((12, 3, 3))
    np.add.at(both, targets, values)
    np.add.at(both, sources, values)
    np.testing.assert_allclose(graph.scatter(values), signed, atol=1e-12)
    np.testing.assert_allclose(graph.accumulate(values), both, atol=1e-12)


def _small_problem(
    seed: int,
) -> tuple[DirectionSolver, DirectionGraph, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    scene = positioning_scene(6, 20, generator)
    rays = add_noise(scene.rays, 1e-2, generator)
    count = 6 + 20
    graph = DirectionGraph(
        6,
        count,
        scene.camera_indices,
        6 + scene.point_indices,
        rays,
        np.ones(len(rays)),
    )
    solver = DirectionSolver(
        BataDirectionResidualFunction(),
        HuberRobustKernel(0.01),
        1e-5,
        100,
        1e-5,
        1e-10,
        True,
        AutomaticLinearSystemSolver(),
        None,
    )
    positions = np.concatenate([scene.centers, scene.points]) + generator.normal(
        0.0, 0.1, (count, 3)
    )
    scales = generator.uniform(0.5, 1.5, len(rays))
    return (solver, graph, positions, scales)


def test_the_predicted_decrease_matches_the_cost_for_short_steps() -> None:
    solver, graph, positions, scales = _small_problem(17)
    laplacian_solver = BlockLaplacianSolver.from_graph(
        graph, AutomaticLinearSystemSolver()
    )
    is_fixed_node = graph.fixed_nodes()
    is_fixed_scale = solver.fixed_scales(graph)
    cost = solver.cost(graph, positions, scales)
    for damping in (1e4, 1e6):
        step = solver.step(
            laplacian_solver, positions, scales, damping, is_fixed_node, is_fixed_scale
        )
        actual = cost - solver.cost(
            graph, positions + step.positions, scales + step.scales
        )
        assert step.predicted_decrease > 0.0
        assert math.isclose(actual, step.predicted_decrease, rel_tol=1e4 / damping)


def test_the_gradient_norm_matches_finite_differences() -> None:
    solver, graph, positions, scales = _small_problem(18)
    laplacian_solver = BlockLaplacianSolver.from_graph(
        graph, AutomaticLinearSystemSolver()
    )
    is_fixed_node = graph.fixed_nodes()
    is_fixed_scale = solver.fixed_scales(graph)
    step = solver.step(
        laplacian_solver, positions, scales, 1.0, is_fixed_node, is_fixed_scale
    )
    epsilon = 1e-6
    gradients: list[float] = []
    for node in np.flatnonzero(~is_fixed_node):
        for axis in range(3):
            shift = np.zeros_like(positions)
            shift[node, axis] = epsilon
            gradients.append(
                (
                    solver.cost(graph, positions + shift, scales)
                    - solver.cost(graph, positions - shift, scales)
                )
                / (2.0 * epsilon)
            )
    for edge in np.flatnonzero(~is_fixed_scale):
        shift = np.zeros_like(scales)
        shift[edge] = epsilon
        gradients.append(
            (
                solver.cost(graph, positions, scales + shift)
                - solver.cost(graph, positions, scales - shift)
            )
            / (2.0 * epsilon)
        )
    assert math.isclose(
        step.gradient_norm,
        float(np.linalg.norm(np.array(gradients), np.inf)),
        rel_tol=1e-5,
    )


def test_a_collapsed_trust_region_counts_as_convergence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Near the minimum rounding can leave no step that lowers the cost, so
    # every step is rejected until the radius falls below Ceres' 1e-32,
    # which Ceres reports as convergence. A flat cost rejects every step.
    generator = np.random.default_rng(3)
    scene = positioning_scene(20, 200, generator)
    observations = ObservationRays(
        scene.camera_indices,
        scene.point_indices,
        add_noise(scene.rays, 2e-3, generator),
        20,
        200,
    )

    def flat_cost(*_: object) -> float:
        return 1.0

    monkeypatch.setattr(DirectionSolver, "cost", flat_cost)
    result = GlobalPositioner(
        GlobalPositioningParameters(max_iterations=1000)
    ).position(observations)
    assert result.is_converged
    assert 0 < result.iterations < 1000


def test_joint_positioning_reaches_the_minimum() -> None:
    # A ring seen through tracks of four views: the scales and positions move
    # together along a flat valley, where steps without the scale projection
    # stop far from the minimum.
    generator = np.random.default_rng(19)
    scene = positioning_scene(120, 2400, generator, track_length=4)
    observations = ObservationRays(
        scene.camera_indices,
        scene.point_indices,
        add_noise(scene.rays, 2e-3, generator),
        120,
        2400,
    )
    tight = GlobalPositioner(
        GlobalPositioningParameters(
            function_tolerance=1e-15, gradient_tolerance=1e-14, max_iterations=1000
        )
    ).position(observations)
    projected = GlobalPositioner().position(observations)
    plain = GlobalPositioner(
        GlobalPositioningParameters(is_scale_projected=False)
    ).position(observations)
    assert tight.is_converged, tight.iterations
    distance = float(np.max(np.linalg.norm(projected.centers - tight.centers, axis=1)))
    plain_distance = float(
        np.max(np.linalg.norm(plain.centers - tight.centers, axis=1))
    )
    assert distance < 0.25 * plain_distance
    assert projected.iterations < plain.iterations


def _two_blocks(link_count: int) -> tuple[np.ndarray, RelativeDirections]:
    generator = np.random.default_rng(20)
    count = 10
    centers = np.concatenate(
        [
            generator.normal(size=(count, 3)),
            generator.normal(size=(count, 3)) + np.array([10.0, 0.0, 0.0]),
        ]
    )
    block = [(i, j) for i in range(count) for j in range(i + 1, count)]
    links = [(index, count + index) for index in range(link_count)]
    pairs = np.array(block + [(i + count, j + count) for i, j in block] + links)
    directions = unit(centers[pairs[:, 1]] - centers[pairs[:, 0]])
    return (centers, RelativeDirections(pairs, directions, 2 * count))


@pytest.mark.parametrize("method", [BATA, LUD])
def test_blocks_joined_by_one_direction_are_separate_rigid_components(
    method: Choice,
) -> None:
    centers, directions = _two_blocks(1)
    result = _position(method, ObservationRays.empty(20), directions)
    assert result.is_rigidity_checked
    np.testing.assert_array_equal(result.camera_component_indices, [0] * 10 + [1] * 10)
    assert np.all(result.is_camera_determined)
    for members in (slice(0, 10), slice(10, 20)):
        assert (
            np.max(similarity_errors(result.centers[members], centers[members])) < 1e-8
        )
    joined = _position(method, ObservationRays.empty(20), _two_blocks(2)[1])
    np.testing.assert_array_equal(joined.camera_component_indices, [0] * 20)
    assert np.max(similarity_errors(joined.centers, centers)) < 1e-3


def test_camera_groups_sharing_one_point_are_separate_rigid_components() -> None:
    generator = np.random.default_rng(21)
    first = positioning_scene(8, 120, generator)
    second = positioning_scene(8, 120, generator)
    shared_point = first.points[:1]
    camera_indices = np.concatenate(
        [first.camera_indices, second.camera_indices + 8, [8, 9]]
    )
    point_indices = np.concatenate(
        [first.point_indices, second.point_indices + 120, [0, 0]]
    )
    rays = np.concatenate(
        [
            first.rays,
            second.rays,
            shared_point - second.centers[:2] + 0.0,
        ]
    )
    observations = ObservationRays(camera_indices, point_indices, rays, 16, 240)
    result = GlobalPositioner().position(observations)
    np.testing.assert_array_equal(result.camera_component_indices, [0] * 8 + [1] * 8)
    assert np.all(result.is_camera_determined)


def _strip(count: int, lateral: float, seed: int) -> tuple[np.ndarray, DirectionGraph]:
    # Cameras along a line with lateral offsets, each joined to the next two.
    generator = np.random.default_rng(seed)
    positions = np.column_stack(
        [
            np.arange(count, dtype=np.float64),
            lateral * generator.normal(size=(count, 2)),
        ]
    )
    pairs = np.array(
        [(i, i + 1) for i in range(count - 1)] + [(i, i + 2) for i in range(count - 2)]
    )
    return (
        positions,
        DirectionGraph(
            count,
            count,
            pairs[:, 0],
            pairs[:, 1],
            unit(positions[pairs[:, 1]] - positions[pairs[:, 0]]),
            np.ones(len(pairs)),
        ),
    )


def _rigid_labels(
    graph: DirectionGraph,
    positions: np.ndarray,
    rigidity: RigidComponentFinder | None = None,
) -> np.ndarray:
    analysis = rigidity if rigidity is not None else RigidComponentFinder()
    return analysis.components(graph, positions, math.radians(1.0)).labels


@pytest.mark.parametrize("lateral", [1.0, 1e-2, 1e-4, 1e-6])
def test_long_nearly_collinear_strips_are_one_rigid_component(lateral: float) -> None:
    # The smallest pivot of the strip's reduced matrix falls as n⁻⁴, to 1e-11 at
    # 2000 cameras, so a rank decided on it splits the strip at random; local
    # rules merge it whatever its length.
    positions, graph = _strip(2000, lateral, 22)
    np.testing.assert_array_equal(_rigid_labels(graph, positions), 0)


def test_parallel_rigidity_of_lines_and_the_size_limit() -> None:
    positions, graph = _strip(600, 1.0, 22)
    line = positions.copy()
    line[:, 1:] = 0.0
    assert len(np.unique(_rigid_labels(graph, line))) > 600 // 3
    limited = RigidComponentFinder(max_dense_size=10)
    components = limited.components(graph, line, math.radians(1.0))
    assert not components.is_exact
    np.testing.assert_array_equal(components.labels, np.arange(600))
    assert limited.components(graph, positions, math.radians(1.0)).is_exact
    with pytest.raises(ValueError, match="tolerance"):
        _ = RigidComponentFinder(tolerance=0.0)
    with pytest.raises(ValueError, match="pivot_tolerance"):
        _ = RigidComponentFinder(pivot_tolerance=1.0)
    with pytest.raises(ValueError, match="max_dense_size"):
        _ = RigidComponentFinder(max_dense_size=-1)


def _linked_blocks(
    spreads: list[float],
) -> tuple[np.ndarray, DirectionGraph]:
    # Two rigid blocks of 10 cameras joined by one direction and by one
    # two-view track per spread, whose point sees the two cameras at that angle.
    generator = np.random.default_rng(24)
    count = 10
    centers = np.concatenate(
        [
            generator.normal(size=(count, 3)),
            generator.normal(size=(count, 3)) + np.array([10.0, 0.0, 0.0]),
        ]
    )
    block = [(i, j) for i in range(count) for j in range(i + 1, count)]
    pairs = block + [(i + count, j + count) for i, j in block] + [(0, count)]
    sources = [pair[0] for pair in pairs]
    targets = [pair[1] for pair in pairs]
    points: list[np.ndarray] = []
    for index, spread in enumerate(spreads):
        first, second = 1 + index, count + 1 + index
        ends = centers[[first, second]]
        middle = np.mean(ends, axis=0, keepdims=True)
        offset = np.diff(ends, axis=0)
        baseline = float(np.linalg.norm(offset))
        across = unit(LinearAlgebra.cross(offset, generator.normal(size=(1, 3))))
        points.append(middle + across * 0.5 * baseline / math.tan(0.5 * spread))
        node = 2 * count + index
        sources += [first, second]
        targets += [node, node]
    positions = np.concatenate([centers, *points])
    source_array, target_array = np.array(sources), np.array(targets)
    return (
        positions,
        DirectionGraph(
            2 * count,
            len(positions),
            source_array,
            target_array,
            unit(positions[target_array] - positions[source_array]),
            np.ones(len(sources)),
        ),
    )


@pytest.mark.parametrize("spread", [0.5, 1e-1, 1e-2, 1e-4, 1e-6])
def test_one_two_view_track_leaves_linked_blocks_flexible(spread: float) -> None:
    # One direction and one track leave the relative scale of the blocks free
    # at any spread; a pseudo-inverse of the far point's block used to hide
    # this flex below a spread of 1e-4.
    positions, graph = _linked_blocks([spread])
    np.testing.assert_array_equal(_rigid_labels(graph, positions), [0] * 10 + [1] * 10)


def test_two_two_view_tracks_join_linked_blocks() -> None:
    positions, graph = _linked_blocks([0.3, 0.4])
    np.testing.assert_array_equal(_rigid_labels(graph, positions), 0)
    # Points whose rays spread by less than the minimum take no part.
    far_positions, far_graph = _linked_blocks([0.3, 1e-3])
    np.testing.assert_array_equal(
        _rigid_labels(far_graph, far_positions), [0] * 10 + [1] * 10
    )


def test_points_with_nearly_parallel_rays_are_left_out_of_rigidity() -> None:
    # Far points fix nothing across their rays; the near points alone fix the
    # cameras, which must neither split nor depend on the far ones.
    generator = np.random.default_rng(23)
    scene = positioning_scene(30, 300, generator)
    far = unit(generator.normal(size=(20, 3))) * 1e8
    points = np.concatenate([scene.points, far])
    cameras = np.concatenate([scene.camera_indices, np.repeat(np.arange(30), 20)])
    point_nodes = 30 + np.concatenate(
        [scene.point_indices, np.tile(np.arange(20), 30) + 300]
    )
    positions = np.concatenate([scene.centers, points])
    graph = DirectionGraph(
        30,
        30 + len(points),
        cameras,
        point_nodes,
        unit(positions[point_nodes] - positions[cameras]),
        np.ones(len(cameras)),
    )
    np.testing.assert_array_equal(_rigid_labels(graph, positions), 0)
    only_far = DirectionGraph(
        30,
        30 + len(points),
        cameras[point_nodes >= 330],
        point_nodes[point_nodes >= 330],
        unit(
            positions[point_nodes[point_nodes >= 330]]
            - positions[cameras[point_nodes >= 330]]
        ),
        np.ones(int(np.sum(point_nodes >= 330))),
    )
    np.testing.assert_array_equal(_rigid_labels(only_far, positions), -1)


def test_empty_observations_leave_the_cameras_to_the_directions() -> None:
    empty = ObservationRays.empty(4)
    assert (empty.camera_count, empty.point_count, len(empty.rays)) == (4, 0, 0)


def test_tracks_too_short_for_the_solve_position_nothing() -> None:
    # Every track of two observations is below the minimum track length of
    # three, so the solve has no measurement.
    scene = positioning_scene(6, 40, np.random.default_rng(3))
    is_kept = np.zeros(len(scene.rays), dtype=np.bool_)
    for point in range(40):
        is_kept[np.flatnonzero(np.equal(scene.point_indices, point))[:2]] = True
    observations = ObservationRays(
        scene.camera_indices[is_kept],
        scene.point_indices[is_kept],
        scene.rays[is_kept],
        6,
        40,
    )
    result = GlobalPositioner().position(observations)
    assert not np.any(result.is_camera_determined)
    assert not np.any(result.is_point_determined)


def test_ray_scope_drops_the_outlier_rather_than_the_point() -> None:
    # A point pulled along an outlier ray loses all its rays under the point
    # scope; under the ray scope only the outlier leaves, and the point is
    # moved back onto its remaining rays.
    generator = np.random.default_rng(25)
    scene = positioning_scene(150, 3000, generator)
    rays = unit(scene.rays + generator.normal(scale=0.002, size=scene.rays.shape))
    is_outlier = generator.random(len(rays)) < 0.1
    rays[is_outlier] = unit(generator.normal(size=(int(is_outlier.sum()), 3)))
    observations = ObservationRays(
        scene.camera_indices, scene.point_indices, rays, 150, 3000
    )

    def unused(scope: RejectionScope) -> tuple[int, int]:
        result = GlobalPositioner(
            GlobalPositioningParameters(rejection=MeasurementRejector(scope=scope))
        ).position(observations)
        is_used = ~np.isnan(result.observation_scales)
        return (
            int(np.sum(~is_used & ~is_outlier)),
            int(np.sum(is_used & is_outlier)),
        )

    point_inliers, point_outliers = unused(RejectionScope.POINT)
    ray_inliers, ray_outliers = unused(RejectionScope.RAY)
    assert ray_inliers < 0.5 * point_inliers
    assert ray_outliers <= max(point_outliers, 0.01 * int(is_outlier.sum()))


def test_rejection_keeps_points_from_escaping_along_outlier_rays() -> None:
    generator = np.random.default_rng(25)
    scene = positioning_scene(150, 3000, generator)
    rays = unit(scene.rays + generator.normal(scale=0.002, size=scene.rays.shape))
    is_outlier = generator.random(len(rays)) < 0.1
    rays[is_outlier] = unit(generator.normal(size=(int(is_outlier.sum()), 3)))
    observations = ObservationRays(
        scene.camera_indices, scene.point_indices, rays, 150, 3000
    )

    def solved(
        rejection: MeasurementRejector | None, iterations: int
    ) -> tuple[float, int]:
        result = GlobalPositioner(
            GlobalPositioningParameters(
                max_iterations=iterations, function_tolerance=1e-12, rejection=rejection
            )
        ).position(observations)
        middle = np.mean(result.centers, axis=0)
        radius = float(np.median(np.linalg.norm(result.centers - middle, axis=1)))
        distances = np.linalg.norm(result.points - middle, axis=1) / radius
        errors = similarity_errors(result.centers, scene.centers)
        return (float(np.max(errors)), int(np.sum(distances > 100.0)))

    kept_error, kept_escaped = solved(None, 300)
    error, escaped = solved(MeasurementRejector(), 100)
    long_error, long_escaped = solved(MeasurementRejector(), 300)
    # Measured: 80 points beyond 100 radii and an error of 0.24 without
    # rejection; 1 point, triangulated after leaving the solve, and 0.013 with it.
    assert kept_escaped >= 40
    assert max(escaped, long_escaped) <= 2
    assert max(error, long_error) < 0.1 * kept_error
    with pytest.raises(ValueError, match="max_angle"):
        _ = MeasurementRejector(max_angle=0.0)
    with pytest.raises(ValueError, match="step_count"):
        _ = MeasurementRejector(step_count=0)


def test_a_warm_start_far_from_the_origin_converges_as_far() -> None:
    generator = np.random.default_rng(0)
    scene = positioning_scene(60, 1200, generator)
    observations = ObservationRays(
        scene.camera_indices,
        scene.point_indices,
        unit(scene.rays + generator.normal(size=scene.rays.shape) * 1e-3),
        60,
        1200,
    )
    start = scene.centers + generator.normal(size=scene.centers.shape) * 0.5
    costs = [
        GlobalPositioner(
            GlobalPositioningParameters(
                initializer=WarmStartPositionInitializer(start + origin),
                function_tolerance=1e-8,
                rejection=None,
                max_iterations=300,
            )
        )
        .position(observations)
        .cost
        for origin in (np.zeros(3), np.array([-3.9e6, 3.3e6, 3.7e6]))
    ]
    assert math.isclose(costs[0], costs[1], rel_tol=1e-6)


@pytest.mark.parametrize("tilt", [0.0, 1e-4])
def test_a_flat_chain_along_the_axes_is_not_rigid(tilt: float) -> None:
    # Two cameras and a point between them in a plane of the axes: the point slides
    # along either ray, whatever the last camera's distance, so nothing fixes a shape.
    generator = np.random.default_rng(0)
    edges = np.array([[0, 1], [0, 3], [2, 3]])
    for _ in range(200):
        positions = generator.normal(size=(4, 3))
        positions[:, 2] *= tilt
        directions = unit(positions[edges[:, 1]] - positions[edges[:, 0]])
        graph = DirectionGraph(3, 4, edges[:, 0], edges[:, 1], directions, np.ones(3))
        labels = RigidComponentFinder().components(graph, positions, 1e-2).labels
        assert not np.array_equal(labels, [0, 0, 0])


def test_a_point_seen_by_many_loose_cameras_is_eliminated_fast() -> None:
    # Work cubic in the 800 rays takes several seconds, a dense product a tenth of one.
    count = 800
    positions = np.random.default_rng(0).normal(size=(count + 1, 3))
    cameras = np.arange(count)
    points = np.full(count, count)
    directions = unit(positions[points] - positions[cameras])
    bodies = RigidBodyFinder().find(count + 1, cameras, points, directions)
    constraints = BodyConstraints.from_bodies(
        bodies, positions, count, cameras, points, directions
    )
    start = time.process_time()
    matrix = constraints.reduced_matrix(
        np.ones(count, dtype=np.bool_),
        np.zeros(count, dtype=np.bool_),
        cameras,
        np.arange(1),
    )
    assert time.process_time() - start < 2.0
    # Every camera slides along its own ray without moving the point.
    np.testing.assert_allclose(matrix @ directions.ravel(), 0.0, atol=1e-12)
    slides = np.zeros(3 * count)
    slides[:3] = directions[0]
    np.testing.assert_allclose(matrix @ slides, 0.0, atol=1e-12)


def test_a_point_of_many_rays_does_not_spread_the_others_out_in_memory() -> None:
    # One landmark that every camera of a plane sees among many that three see: a
    # dense product of all their rows takes 250 MB, one of the landmark's rows 35.
    count, small_count = 300, 1500
    generator = np.random.default_rng(0)
    positions = np.zeros((count + small_count + 1, 3))
    positions[:, :2] = generator.normal(size=(len(positions), 2))
    cameras = np.concatenate(
        [np.arange(count)]
        + [generator.choice(count, 3, replace=False) for _ in range(small_count)]
    )
    points = count + np.concatenate(
        [np.zeros(count, dtype=np.int64), np.repeat(np.arange(small_count) + 1, 3)]
    )
    directions = unit(positions[points] - positions[cameras])
    bodies = RigidBodyFinder().find(len(positions), cameras, points, directions)
    constraints = BodyConstraints.from_bodies(
        bodies, positions, count, cameras, points, directions
    )
    edge_count = len(cameras)
    tracemalloc.start()
    try:
        matrix = constraints.reduced_matrix(
            np.ones(edge_count, dtype=np.bool_),
            np.zeros(edge_count, dtype=np.bool_),
            cameras[:count],
            np.arange(small_count + 1),
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 100e6
    # The shape scales without breaking any direction.
    np.testing.assert_allclose(matrix @ positions[:count].ravel(), 0.0, atol=1e-10)
