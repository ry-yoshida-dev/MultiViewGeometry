import functools
import math
from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import (
    CauchyRobustKernel,
    GemanMcClureRobustKernel,
    GlobalRotationAverager,
    HalfNormRobustKernel,
    HuberRobustKernel,
    L1SolverMethod,
    LinearSystemMethod,
    RelativeRotations,
    RobustKernel,
    RotationAveragingParameters,
    RotationInitializationMethod,
)
from multi_view_geometry.rotation_averaging import (
    ChordalRotationInitializer,
    SpanningTreeRotationInitializer,
)

from .multi_view_scenes import (
    camera_pairs,
    random_rotations,
    relative_rotations,
    rotation_errors,
)

ONE_DEGREE = math.radians(1.0)


def _scene(
    count: int, noise: float, outlier_ratio: float, seed: int = 0, degree: int = 10
) -> tuple[np.ndarray, RelativeRotations, np.ndarray]:
    generator = np.random.default_rng(seed)
    rotations = random_rotations(count, generator)
    pairs = camera_pairs(count, degree, generator)
    matrices, is_outlier = relative_rotations(
        rotations, pairs, noise, outlier_ratio, generator
    )
    return (rotations, RelativeRotations(pairs, matrices, count), is_outlier)


@pytest.mark.parametrize("initialization", list(RotationInitializationMethod))
def test_noise_free_rotations_are_recovered_exactly(
    initialization: RotationInitializationMethod,
) -> None:
    truth, relative, _ = _scene(80, 0.0, 0.0)
    result = GlobalRotationAverager(
        RotationAveragingParameters(initialization=initialization)
    ).average(relative)
    assert np.max(rotation_errors(result.rotations, truth)) < 1e-10
    assert np.max(result.residual_angles) < 1e-10
    assert result.is_converged
    # The gauge: the first camera keeps the identity.
    np.testing.assert_allclose(result.rotations[:1], np.eye(3)[np.newaxis], atol=1e-14)


@pytest.mark.parametrize("initialization", list(RotationInitializationMethod))
def test_noisy_rotations_reach_the_noise_level(
    initialization: RotationInitializationMethod,
) -> None:
    truth, relative, _ = _scene(200, 2.0 * ONE_DEGREE, 0.0)
    result = GlobalRotationAverager(
        RotationAveragingParameters(initialization=initialization)
    ).average(relative)
    errors = rotation_errors(result.rotations, truth)
    # Each camera averages about ten measurements of 2 degrees RMS.
    assert np.median(errors) < 0.7 * ONE_DEGREE
    assert np.max(errors) < 2.5 * ONE_DEGREE


def test_chordal_start_rejects_a_fifth_of_outliers() -> None:
    truth, relative, is_outlier = _scene(300, 2.0 * ONE_DEGREE, 0.2)
    result = GlobalRotationAverager().average(relative)
    errors = rotation_errors(result.rotations, truth)
    assert np.median(errors) < 0.8 * ONE_DEGREE
    assert np.percentile(errors, 99) < 3.0 * ONE_DEGREE
    is_flagged = result.residual_angles > 10.0 * ONE_DEGREE
    assert np.mean(is_flagged[is_outlier]) > 0.95
    assert np.mean(is_flagged[~is_outlier]) < 0.01


def test_spanning_tree_follows_the_heaviest_measurements() -> None:
    truth, relative, is_outlier = _scene(100, 0.0, 0.3)
    weights = np.where(is_outlier, 1.0, 100.0)
    weighted = RelativeRotations(relative.pairs, relative.matrices, 100, weights)
    rotations = SpanningTreeRotationInitializer().initialize(weighted)
    assert np.max(rotation_errors(rotations, truth)) < 1e-10


@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_spanning_tree_does_not_depend_on_the_scale_of_the_weights(
    scale: float,
) -> None:
    truth, relative, is_outlier = _scene(100, 0.0, 0.3)
    weights = np.where(is_outlier, 1.0, 100.0) * scale
    weighted = RelativeRotations(relative.pairs, relative.matrices, 100, weights)
    rotations = SpanningTreeRotationInitializer().initialize(weighted)
    assert np.max(rotation_errors(rotations, truth)) < 1e-10


@pytest.mark.parametrize("initialization", list(RotationInitializationMethod))
def test_both_starts_reject_a_fifth_of_outliers(
    initialization: RotationInitializationMethod,
) -> None:
    truth, relative, _ = _scene(200, ONE_DEGREE, 0.2, seed=3)
    result = GlobalRotationAverager(
        RotationAveragingParameters(initialization=initialization)
    ).average(relative)
    errors = rotation_errors(result.rotations, truth)
    assert np.percentile(errors, 95) < 3.0 * ONE_DEGREE
    assert np.max(errors) < 5.0 * ONE_DEGREE


@pytest.mark.parametrize("method", list(L1SolverMethod))
def test_large_graphs_with_two_fifths_of_outliers_are_averaged(
    method: L1SolverMethod,
) -> None:
    # Before the L1 stage solved each linearization, 509 of these 2000 cameras
    # ended more than 10 degrees off.
    count = 2000 if method is L1SolverMethod.ADMM else 500
    truth, relative, is_outlier = _scene(count, 2.0 * ONE_DEGREE, 0.4, degree=12)
    result = GlobalRotationAverager(
        RotationAveragingParameters(l1_solver=method.build())
    ).average(relative)
    errors = rotation_errors(result.rotations, truth)
    inliers = np.bincount(relative.pairs[~is_outlier].ravel(), minlength=count)
    outliers = np.bincount(relative.pairs[is_outlier].ravel(), minlength=count)
    is_failed = errors > 10.0 * ONE_DEGREE
    assert np.median(errors) < 0.8 * ONE_DEGREE
    assert np.mean(is_failed) < 0.025
    # Nearly every failure is a camera with no more inlier than outlier measurements.
    assert np.sum(is_failed & (inliers > outliers)) <= 0.2 * np.sum(is_failed) + 2


def test_the_l1_cost_decreases_with_every_linearization() -> None:
    _, relative, _ = _scene(500, 2.0 * ONE_DEGREE, 0.4, degree=12, seed=5)
    result = GlobalRotationAverager(
        RotationAveragingParameters(l1_cost_tolerance=1e-12, irls_iterations=0)
    ).average(relative)
    costs = result.l1_costs
    assert len(costs) == result.l1_iterations + 1
    assert np.all(np.diff(costs) < 0.0)
    stopped = GlobalRotationAverager(
        RotationAveragingParameters(l1_cost_tolerance=0.05, irls_iterations=0)
    ).average(relative)
    assert stopped.is_converged
    assert stopped.l1_iterations < result.l1_iterations
    assert costs[-1] < stopped.l1_costs[-1]


def test_a_second_averaging_without_the_flagged_measurements_keeps_the_inliers() -> (
    None
):
    truth, relative, is_outlier = _scene(300, 2.0 * ONE_DEGREE, 0.3, seed=4)
    first = GlobalRotationAverager().average(relative)
    is_kept = first.inlier_mask(10.0 * ONE_DEGREE)
    assert np.mean(is_kept[is_outlier]) < 0.05
    assert np.mean(is_kept[~is_outlier]) > 0.99
    second = GlobalRotationAverager().average(relative.subset(is_kept))
    assert len(second.residual_angles) == int(np.count_nonzero(is_kept))
    errors = rotation_errors(second.rotations, truth)
    assert np.percentile(errors, 99) < 3.0 * ONE_DEGREE
    with pytest.raises(ValueError, match="mask"):
        _ = relative.subset(is_kept[1:])


def test_refinement_improves_on_the_start() -> None:
    truth, relative, _ = _scene(150, 3.0 * ONE_DEGREE, 0.0)
    start = SpanningTreeRotationInitializer().initialize(relative)
    result = GlobalRotationAverager(
        RotationAveragingParameters(
            initialization=RotationInitializationMethod.SPANNING_TREE
        )
    ).average(relative)
    assert np.median(rotation_errors(result.rotations, truth)) < 0.5 * np.median(
        rotation_errors(start, truth)
    )


def test_components_get_their_own_gauge_and_lonely_cameras_none() -> None:
    generator = np.random.default_rng(1)
    truth = random_rotations(9, generator)
    pairs = np.array([[0, 1], [1, 2], [2, 0], [4, 5], [5, 6], [6, 7], [7, 4]])
    matrices, _ = relative_rotations(truth, pairs, 0.0, 0.0, generator)
    result = GlobalRotationAverager().average(RelativeRotations(pairs, matrices, 9))
    np.testing.assert_array_equal(
        result.component_indices, [0, 0, 0, -1, 1, 1, 1, 1, -1]
    )
    np.testing.assert_array_equal(result.is_estimated, result.component_indices >= 0)
    assert result.component_count == 2
    assert np.all(np.isnan(result.rotations[[3, 8]]))
    np.testing.assert_allclose(result.rotations[[0, 4]], [np.eye(3)] * 2, atol=1e-14)
    for members in ([0, 1, 2], [4, 5, 6, 7]):
        assert (
            np.max(rotation_errors(result.rotations[members], truth[members])) < 1e-10
        )


def test_one_measurement_fixes_two_cameras_and_none_fixes_nothing() -> None:
    generator = np.random.default_rng(2)
    truth = random_rotations(3, generator)
    single = truth[1:2] @ np.swapaxes(truth[:1], -1, -2)
    result = GlobalRotationAverager().average(
        RelativeRotations(np.array([[0, 1]]), single, 3)
    )
    np.testing.assert_allclose(result.rotations[1:2], single, atol=1e-12)
    np.testing.assert_array_equal(result.is_estimated, [True, True, False])
    empty = GlobalRotationAverager().average(
        RelativeRotations(np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3, 3)), 3)
    )
    assert not np.any(empty.is_estimated)
    assert empty.residual_angles.shape == (0,)


def test_reversed_and_repeated_pairs_count_alike() -> None:
    truth, relative, _ = _scene(30, 0.0, 0.0)
    pairs = np.concatenate([relative.pairs, relative.pairs[:, ::-1]])
    matrices = np.concatenate(
        [relative.matrices, np.swapaxes(relative.matrices, -1, -2)]
    )
    for method in RotationInitializationMethod:
        result = GlobalRotationAverager(
            RotationAveragingParameters(initialization=method)
        ).average(RelativeRotations(pairs, matrices, 30))
        assert np.max(rotation_errors(result.rotations, truth)) < 1e-10


@pytest.mark.parametrize(
    "kernel",
    [
        GemanMcClureRobustKernel(math.radians(5.0)),
        CauchyRobustKernel(math.radians(5.0)),
        HuberRobustKernel(math.radians(5.0)),
        HalfNormRobustKernel(math.radians(5.0)),
    ],
)
def test_kernels_and_solvers_agree_on_clean_data(kernel: RobustKernel) -> None:
    truth, relative, _ = _scene(60, ONE_DEGREE, 0.0)
    results = [
        GlobalRotationAverager(
            RotationAveragingParameters(
                kernel=kernel,
                linear_solver=method.build(),
                l1_step_tolerance=1e-9,
                irls_step_tolerance=1e-9,
            )
        ).average(relative)
        for method in LinearSystemMethod
    ]
    for result in results[1:]:
        np.testing.assert_allclose(results[0].rotations, result.rotations, atol=1e-7)
    assert np.median(rotation_errors(results[0].rotations, truth)) < ONE_DEGREE


def test_weights_scale_the_least_squares_only_when_asked() -> None:
    truth, relative, is_outlier = _scene(60, 0.0, 0.1)
    weights = np.where(is_outlier, 1e-6, 1.0)
    weighted = RelativeRotations(relative.pairs, relative.matrices, 60, weights)
    plain = ChordalRotationInitializer().initialize(weighted)
    scaled = ChordalRotationInitializer(is_weighted=True).initialize(weighted)
    assert np.max(rotation_errors(scaled, truth)) < 1e-4
    assert np.max(rotation_errors(plain, truth)) > 1e-2


def test_skipping_both_stages_returns_the_start() -> None:
    _, relative, _ = _scene(40, ONE_DEGREE, 0.0)
    result = GlobalRotationAverager(
        RotationAveragingParameters(l1_iterations=0, irls_iterations=0)
    ).average(relative)
    start = ChordalRotationInitializer().initialize(relative)
    np.testing.assert_array_equal(result.rotations, start)
    assert (result.l1_iterations, result.irls_iterations) == (0, 0)
    assert result.is_converged


def test_invalid_measurements_are_rejected() -> None:
    rotation = np.eye(3)[np.newaxis]
    with pytest.raises(ValueError, match="different nodes"):
        _ = RelativeRotations(np.array([[1, 1]]), rotation, 3)
    with pytest.raises(ValueError, match="lie in"):
        _ = RelativeRotations(np.array([[0, 3]]), rotation, 3)
    with pytest.raises(ValueError, match="shape"):
        _ = RelativeRotations(np.array([[0, 1]]), np.eye(3), 3)
    with pytest.raises(ValueError, match="orthogonal"):
        _ = RelativeRotations(np.array([[0, 1]]), 2.0 * rotation, 3)
    with pytest.raises(ValueError, match="positive"):
        _ = RelativeRotations(np.array([[0, 1]]), rotation, 3, weights=np.zeros(1))
    with pytest.raises(ValueError, match="integers"):
        _ = RelativeRotations(np.array([[0.0, 1.0]]), rotation, 3)


@pytest.mark.parametrize(
    "create",
    [
        functools.partial(RotationAveragingParameters, l1_iterations=-1),
        functools.partial(RotationAveragingParameters, irls_iterations=-1),
        functools.partial(RotationAveragingParameters, l1_step_tolerance=math.inf),
        functools.partial(RotationAveragingParameters, irls_step_tolerance=-1.0),
        functools.partial(RotationAveragingParameters, l1_cost_tolerance=0.0),
    ],
)
def test_invalid_parameters_are_rejected(
    create: Callable[[], RotationAveragingParameters],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = create()


def test_initialization_capabilities() -> None:
    assert RotationInitializationMethod.CHORDAL.is_linear_solve
    assert not RotationInitializationMethod.SPANNING_TREE.is_linear_solve
