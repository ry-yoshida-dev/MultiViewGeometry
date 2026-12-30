import math

import numpy as np
import pytest
from array_type import Float64Array
from rotation import (
    NearestRotationSolver,
    RotationMatrix,
    RotationVector,
    RotationVectors,
)

from multi_view_geometry import (
    AlignmentConstraints,
    ClosedFormSimilarityEstimator,
    GaussNewtonSimilarityRefiner,
    MahalanobisSimilarityEstimator,
    PointCorrespondences,
    RobustAlignmentParameters,
    RotationConstraint,
    ScaleConstraint,
    ScaleEstimator,
    Similarities,
    Similarity,
    SimilarityAligner,
    SimilarityEstimator,
    SimilarityMethod,
)

from .similarity_scene import SimilarityScene

SOLVERS: list[SimilarityEstimator] = [
    ClosedFormSimilarityEstimator(),
    ClosedFormSimilarityEstimator(rotation_solver=NearestRotationSolver.QUATERNION),
    ClosedFormSimilarityEstimator(scale_estimator=ScaleEstimator.SYMMETRIC),
    MahalanobisSimilarityEstimator(),
]


def assert_same(
    actual: Similarity, expected: Similarity, tolerance: float = 1e-9
) -> None:
    assert actual.scale == pytest.approx(expected.scale, rel=tolerance)
    np.testing.assert_allclose(actual.rotation, expected.rotation, atol=tolerance)
    np.testing.assert_allclose(
        actual.translation,
        expected.translation,
        atol=tolerance * (1.0 + float(np.linalg.norm(expected.translation))),
    )


def perturbed(similarity: Similarity, step: Float64Array) -> Similarity:
    increment = RotationMatrix.from_rotation(RotationVector(value=step[:3])).value
    return Similarity(
        scale=similarity.scale * float(np.exp(step[3:4]).reshape(())),
        rotation=increment @ similarity.rotation,
        translation=similarity.translation + step[4:],
    )


def assert_minimum(
    scene: SimilarityScene, similarity: Similarity, free: list[int]
) -> None:
    cost = scene.cost(similarity)
    for index in free:
        for sign in (-1.0, 1.0):
            step = np.zeros(7)
            step[index] = sign * 1e-5
            assert scene.cost(perturbed(similarity, step)) >= cost * (1.0 - 1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_exact_pairs_recover_the_transform(solver: SimilarityEstimator) -> None:
    scene = SimilarityScene.generate(10, seed=1)
    assert_same(
        solver.solve(scene.correspondences, AlignmentConstraints()), scene.truth
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_earth_centred_magnitudes_lose_no_precision(
    solver: SimilarityEstimator,
) -> None:
    scene = SimilarityScene.generate(10, seed=2, offset=6.4e6)
    estimate = solver.solve(scene.correspondences, AlignmentConstraints())
    np.testing.assert_allclose(estimate.apply(scene.source), scene.target, atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_minimal_sample_determines_the_transform(solver: SimilarityEstimator) -> None:
    scene = SimilarityScene.generate(3, seed=3)
    assert_same(
        solver.solve(scene.correspondences, AlignmentConstraints()), scene.truth, 1e-7
    )


def test_least_squares_scale_minimizes_isotropic_cost() -> None:
    scene = SimilarityScene.generate(
        30, seed=4, horizontal_sigma=0.5, vertical_sigma=0.5
    )
    estimate = ClosedFormSimilarityEstimator().solve(
        scene.correspondences, AlignmentConstraints()
    )
    assert_minimum(scene, estimate, list(range(7)))


def test_symmetric_scale_is_inverse_consistent() -> None:
    scene = SimilarityScene.generate(
        30, seed=5, horizontal_sigma=0.5, vertical_sigma=0.5
    )
    solver = ClosedFormSimilarityEstimator(scale_estimator=ScaleEstimator.SYMMETRIC)
    forward = solver.solve(scene.correspondences, AlignmentConstraints())
    backward = solver.solve(
        PointCorrespondences.unweighted(scene.target, scene.source),
        AlignmentConstraints(),
    )
    assert_same(backward, forward.inverse)
    assert ScaleEstimator.SYMMETRIC.is_inverse_consistent
    assert not ScaleEstimator.LEAST_SQUARES.is_inverse_consistent


def test_both_estimators_minimize_anisotropic_cost() -> None:
    scene = SimilarityScene.generate(
        40, seed=6, horizontal_sigma=0.2, vertical_sigma=3.0
    )
    constraints = AlignmentConstraints()
    estimate = MahalanobisSimilarityEstimator().solve(
        scene.correspondences, constraints
    )
    closed = ClosedFormSimilarityEstimator().solve(scene.correspondences, constraints)
    assert_minimum(scene, estimate, list(range(7)))
    assert_same(closed, estimate)


def test_mahalanobis_equals_closed_form_for_isotropic_information() -> None:
    scene = SimilarityScene.generate(
        25, seed=7, horizontal_sigma=1.0, vertical_sigma=1.0
    )
    constraints = AlignmentConstraints()
    assert_same(
        MahalanobisSimilarityEstimator().solve(scene.correspondences, constraints),
        ClosedFormSimilarityEstimator().solve(scene.correspondences, constraints),
        1e-8,
    )


def test_mahalanobis_uses_pairs_without_height() -> None:
    scene = SimilarityScene.generate(12, seed=8)
    deviations = np.ones((12, 3))
    deviations[::2, 2] = np.inf
    target = scene.target.copy()
    target[::2, 2] += 1_000.0  # meaningless heights where none was measured
    correspondences = PointCorrespondences.with_standard_deviations(
        scene.source, target, deviations
    )
    estimate = MahalanobisSimilarityEstimator().solve(
        correspondences, AlignmentConstraints()
    )
    assert_same(estimate, scene.truth, 1e-7)


def test_vertical_axis_rotation() -> None:
    scene = SimilarityScene.generate(2, seed=9, is_yaw_only=True)
    constraints = AlignmentConstraints(rotation=RotationConstraint.VERTICAL_AXIS)
    assert constraints.minimal_sample_size == 2
    for solver in SOLVERS:
        assert_same(solver.solve(scene.correspondences, constraints), scene.truth, 1e-8)
    noisy = SimilarityScene.generate(
        30, seed=10, horizontal_sigma=0.3, vertical_sigma=0.3, is_yaw_only=True
    )
    estimate = MahalanobisSimilarityEstimator().solve(
        noisy.correspondences, constraints
    )
    np.testing.assert_allclose(estimate.rotation[2:], [[0.0, 0.0, 1.0]], atol=1e-12)
    assert_minimum(noisy, estimate, [2, 3, 4, 5, 6])
    closed = ClosedFormSimilarityEstimator().solve(noisy.correspondences, constraints)
    assert_same(closed, estimate, 1e-8)


def test_fixed_rotation_and_scale() -> None:
    scene = SimilarityScene.generate(
        10, seed=11, horizontal_sigma=0.1, vertical_sigma=0.1
    )
    constraints = AlignmentConstraints(
        rotation=RotationConstraint.FIXED,
        scale=ScaleConstraint.FIXED,
        fixed_rotation=scene.truth.rotation,
        fixed_scale=scene.truth.scale,
    )
    assert constraints.minimal_sample_size == 1
    assert constraints.degrees_of_freedom == 3
    for solver in SOLVERS:
        estimate = solver.solve(scene.correspondences, constraints)
        np.testing.assert_allclose(estimate.rotation, scene.truth.rotation)
        assert estimate.scale == scene.truth.scale
        residual = scene.target - scene.truth.apply(scene.source)
        np.testing.assert_allclose(
            estimate.translation,
            scene.truth.translation + residual.mean(axis=0),
            atol=1e-9,
        )
    free_scale = AlignmentConstraints(
        rotation=RotationConstraint.FIXED, fixed_rotation=scene.truth.rotation
    )
    assert free_scale.minimal_sample_size == 2
    estimate = MahalanobisSimilarityEstimator().solve(scene.correspondences, free_scale)
    assert_minimum(scene, estimate, [3, 4, 5, 6])


def test_fixed_scale_free_rotation_is_rigid() -> None:
    scene = SimilarityScene.generate(10, seed=12)
    constraints = AlignmentConstraints(
        scale=ScaleConstraint.FIXED, fixed_scale=scene.truth.scale
    )
    for solver in SOLVERS:
        assert_same(solver.solve(scene.correspondences, constraints), scene.truth)


def test_batch_matches_single_solves() -> None:
    scenes = [
        SimilarityScene.generate(6, seed=seed, horizontal_sigma=0.1, vertical_sigma=0.1)
        for seed in range(5)
    ]
    solver = ClosedFormSimilarityEstimator()
    batch, is_valid, _ = solver.solve_batch(
        np.stack([scene.source for scene in scenes]),
        np.stack([scene.target for scene in scenes]),
        np.ones((5, 6)),
        AlignmentConstraints(),
    )
    assert is_valid.all()
    for index, scene in enumerate(scenes):
        assert_same(
            batch.similarity(index),
            solver.solve(scene.correspondences, AlignmentConstraints()),
        )


@pytest.mark.parametrize("solver", SOLVERS)
def test_degenerate_pairs_raise(solver: SimilarityEstimator) -> None:
    line = np.outer(np.arange(5.0), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="determine"):
        _ = solver.solve(
            PointCorrespondences.unweighted(line, line), AlignmentConstraints()
        )
    same = np.ones((4, 3))
    with pytest.raises(ValueError, match="determine"):
        _ = solver.solve(
            PointCorrespondences.unweighted(same, same), AlignmentConstraints()
        )
    with pytest.raises(ValueError, match="at least 3"):
        _ = solver.solve(
            PointCorrespondences.unweighted(line[:2], line[:2]), AlignmentConstraints()
        )
    vertical = np.outer(np.arange(4.0), [0.0, 0.0, 1.0])
    yaw = AlignmentConstraints(rotation=RotationConstraint.VERTICAL_AXIS)
    with pytest.raises(ValueError, match="determine"):
        _ = solver.solve(PointCorrespondences.unweighted(vertical, vertical), yaw)


def test_mahalanobis_rejects_information_that_leaves_the_transform_free() -> None:
    scene = SimilarityScene.generate(5, seed=13)
    deviations = np.full((5, 3), np.inf)
    deviations[:, 2] = 1.0
    correspondences = PointCorrespondences.with_standard_deviations(
        scene.source, scene.target, deviations
    )
    with pytest.raises(ValueError, match="determine"):
        _ = MahalanobisSimilarityEstimator().solve(
            correspondences, AlignmentConstraints()
        )
    # Known almost only along x on the plane z = -y, rotations about y and z move
    # every point alike along x: the information leaves them free, whatever the
    # units.
    generator = np.random.default_rng(0)
    source = generator.normal(size=(6, 3))
    source[:, 2] = -source[:, 1]
    deviations = np.tile([1.0, 10.0**7.5, 10.0**7.5], (6, 1))
    nearly_free = PointCorrespondences.with_standard_deviations(
        source, 2.0 * source + 1.0, deviations
    )
    with pytest.raises(ValueError, match="information"):
        _ = MahalanobisSimilarityEstimator().solve(nearly_free, AlignmentConstraints())


def test_aligner_reports_errors() -> None:
    scene = SimilarityScene.generate(
        20, seed=14, horizontal_sigma=0.1, vertical_sigma=0.4
    )
    result = SimilarityAligner().align(scene.correspondences)
    assert result.inlier_count == 20
    np.testing.assert_allclose(
        result.errors, result.similarity.apply(scene.source) - scene.target
    )
    whitened = result.errors / np.array([0.1, 0.1, 0.4])
    np.testing.assert_allclose(
        result.normalized_errors, np.linalg.norm(whitened, axis=1)
    )
    assert result.root_mean_square_error == pytest.approx(
        float(np.linalg.norm(result.errors)) / math.sqrt(20.0)
    )


def test_method_builds_its_solver() -> None:
    assert isinstance(
        SimilarityMethod.MAHALANOBIS.build(), MahalanobisSimilarityEstimator
    )
    assert isinstance(
        SimilarityMethod.CLOSED_FORM.build(), ClosedFormSimilarityEstimator
    )


def test_invalid_settings_raise() -> None:
    with pytest.raises(ValueError, match="vertical_axis"):
        _ = AlignmentConstraints(vertical_axis=np.zeros(3))
    with pytest.raises(ValueError, match="fixed_scale"):
        _ = AlignmentConstraints(fixed_scale=0.0)
    with pytest.raises(ValueError, match="orthogonal"):
        _ = AlignmentConstraints(fixed_rotation=np.ones((3, 3)))
    with pytest.raises(ValueError, match="degeneracy_tolerance"):
        _ = ClosedFormSimilarityEstimator(degeneracy_tolerance=1.0)
    with pytest.raises(ValueError, match="max_iterations"):
        _ = MahalanobisSimilarityEstimator(max_iterations=-1)
    with pytest.raises(ValueError, match="decrement_tolerance"):
        _ = MahalanobisSimilarityEstimator(decrement_tolerance=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        _ = ClosedFormSimilarityEstimator(refinement_iterations=-1)
    with pytest.raises(ValueError, match="decrement_tolerance"):
        _ = ClosedFormSimilarityEstimator(decrement_tolerance=0.0)
    with pytest.raises(ValueError, match="condition_limit"):
        _ = GaussNewtonSimilarityRefiner(condition_limit=1.0)
    with pytest.raises(ValueError, match="standard_deviations"):
        _ = PointCorrespondences.with_standard_deviations(
            np.zeros((2, 3)), np.zeros((2, 3)), [1.0, 0.0]
        )
    with pytest.raises(ValueError, match="same shape"):
        _ = PointCorrespondences.unweighted(np.zeros((2, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="semi-definite"):
        _ = PointCorrespondences(
            np.zeros((1, 3)), np.zeros((1, 3)), -np.eye(3)[np.newaxis]
        )


def test_mahalanobis_holds_at_regional_extent() -> None:
    generator = np.random.default_rng(21)
    truth = SimilarityScene.generate(3, seed=21).truth
    source = generator.uniform(-1.5e5, 1.5e5, size=(30, 3))
    source[:, 2] *= 1e-2
    sigmas = np.array([0.05, 0.05, 0.1])
    target = truth.apply(source) + generator.normal(size=(30, 3)) * sigmas
    correspondences = PointCorrespondences.with_standard_deviations(
        source, target, np.broadcast_to(sigmas, (30, 3))
    )
    estimate = MahalanobisSimilarityEstimator().solve(
        correspondences, AlignmentConstraints()
    )
    errors = estimate.apply(source) - truth.apply(source)
    assert float(np.max(np.linalg.norm(errors, axis=1))) < 0.1


def test_zero_iterations_return_the_closed_form() -> None:
    scene = SimilarityScene.generate(
        20, seed=22, horizontal_sigma=0.2, vertical_sigma=2.0
    )
    constraints = AlignmentConstraints()
    assert_same(
        MahalanobisSimilarityEstimator(max_iterations=0).solve(
            scene.correspondences, constraints
        ),
        ClosedFormSimilarityEstimator().solve(scene.correspondences, constraints),
        1e-12,
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_pairs_without_any_height_raise(solver: SimilarityEstimator) -> None:
    scene = SimilarityScene.generate(10, seed=23)
    deviations = np.ones((10, 3))
    deviations[:, 2] = np.inf
    correspondences = PointCorrespondences.with_standard_deviations(
        scene.source, scene.target, deviations
    )
    with pytest.raises(ValueError, match="determine"):
        _ = solver.solve(correspondences, AlignmentConstraints())


def test_weights_are_the_strongest_information() -> None:
    scene = SimilarityScene.generate(4, seed=24)
    correspondences = PointCorrespondences.with_standard_deviations(
        scene.source,
        scene.target,
        np.array([[1.0, 1.0, 2.0], [0.5, 0.5, 0.5], [1.0, 1.0, np.inf], [np.inf] * 3]),
    )
    np.testing.assert_allclose(correspondences.weights, [1.0, 4.0, 1.0, 0.0])
    np.testing.assert_array_equal(correspondences.observation_counts, [3, 3, 2, 0])
    np.testing.assert_allclose(
        correspondences.imputation_matrices,
        [
            np.diag([0.0, 0.0, 0.75]),
            np.zeros((3, 3)),
            np.diag([0.0, 0.0, 1.0]),
            np.eye(3),
        ],
        atol=1e-15,
    )
    assert not correspondences.is_isotropic
    assert correspondences.subset(np.arange(1, 2)).is_isotropic


def test_batch_flags_undetermined_groups() -> None:
    scene = SimilarityScene.generate(6, seed=25)
    collinear = np.outer(np.arange(6.0), [1.0, 2.0, 3.0])
    solver = ClosedFormSimilarityEstimator()
    weights = np.ones((3, 6))
    weights[2] = 0.0
    batch, is_valid, _ = solver.solve_batch(
        np.stack([scene.source, collinear, scene.source]),
        np.stack([scene.target, scene.truth.apply(collinear), scene.target]),
        weights,
        AlignmentConstraints(),
    )
    np.testing.assert_array_equal(is_valid, [True, False, False])
    assert np.all(np.isfinite(batch.parameters))
    assert_same(batch.similarity(0), scene.truth)


def test_batch_flags_groups_whose_information_leaves_the_transform_free() -> None:
    scene = SimilarityScene.generate(7, seed=42)
    heights_only = np.zeros((7, 3, 3))
    heights_only[:, 2, 2] = 1.0
    _, is_valid, _ = ClosedFormSimilarityEstimator().solve_batch(
        np.stack([scene.source, scene.source]),
        np.stack([scene.target, scene.target]),
        np.ones((2, 7)),
        AlignmentConstraints(),
        np.stack([np.eye(3) - heights_only, np.zeros((7, 3, 3))]),
    )
    np.testing.assert_array_equal(is_valid, [False, True])


def test_unconverged_fits_are_reported() -> None:
    truth, pairs = flat_site_with_scarce_heights()
    hurried = ClosedFormSimilarityEstimator(
        imputation_iterations=2, refinement_iterations=0
    )
    with pytest.raises(ValueError, match="converge"):
        _ = hurried.solve(pairs, AlignmentConstraints())
    start = hurried.initial_transform(pairs, AlignmentConstraints())
    assert np.all(np.isfinite(start.translation))
    assert_same(
        MahalanobisSimilarityEstimator(initializer=hurried).solve(
            pairs, AlignmentConstraints()
        ),
        truth,
        1e-7,
    )
    with pytest.raises(ValueError, match="converge"):
        _ = MahalanobisSimilarityEstimator(initializer=hurried, max_iterations=1).solve(
            pairs, AlignmentConstraints()
        )
    similarities, is_valid, is_converged = hurried.solve_batch(
        np.stack([pairs.source, pairs.source]),
        np.stack([pairs.target, truth.apply(pairs.source)]),
        np.ones((2, 6)),
        AlignmentConstraints(),
        np.stack([pairs.imputation_matrices, np.zeros((6, 3, 3))]),
    )
    np.testing.assert_array_equal(is_valid, [True, True])
    np.testing.assert_array_equal(is_converged, [False, True])
    assert_same(similarities.similarity(1), truth)


def three_fixes_and_three_heights(seed: int) -> PointCorrespondences:
    """Return three fixes without height and three heights alone, none full."""
    scene = SimilarityScene.generate(
        6, seed=seed, horizontal_sigma=0.01, vertical_sigma=0.01
    )
    deviations = np.full((6, 3), 0.01)
    deviations[:3, 2] = np.inf
    deviations[3:, :2] = np.inf
    target = scene.target.copy()
    target[:3, 2] += 50.0
    target[3:, :2] += 5.0
    return PointCorrespondences.with_standard_deviations(
        scene.source, target, deviations
    )


def flat_site_without_full_points(seed: int) -> PointCorrespondences:
    """Return a flat site with three fixes without height and three heights alone."""
    generator = np.random.default_rng(seed)
    source = np.column_stack(
        [generator.uniform(-150.0, 150.0, (6, 2)), generator.uniform(0.0, 5.0, 6)]
    )
    truth = SimilarityScene.generate(3, seed=seed + 2000).truth
    target = truth.apply(source) + generator.normal(0.0, 0.01, (6, 3))
    target[:3, 2] += 50.0
    target[3:, :2] += 5.0
    deviations = np.full((6, 3), 0.01)
    deviations[:3, 2] = np.inf
    deviations[3:, :2] = np.inf
    return PointCorrespondences.with_standard_deviations(source, target, deviations)


@pytest.mark.parametrize(
    "pairs",
    [three_fixes_and_three_heights(173), flat_site_without_full_points(82)],
    ids=["three_fixes_and_three_heights", "flat_site"],
)
def test_partial_targets_without_a_full_point_converge(
    pairs: PointCorrespondences,
) -> None:
    # Their re-solves crawl along the tilt that three heights fix: a thousand
    # cycles once left these short of convergence, one 2e-2 rad off.
    closed = ClosedFormSimilarityEstimator().solve(pairs, AlignmentConstraints())
    maximum_likelihood = MahalanobisSimilarityEstimator(
        initializer=ClosedFormSimilarityEstimator(
            imputation_iterations=0, refinement_iterations=0
        )
    ).solve(pairs, AlignmentConstraints())
    assert_same(closed, maximum_likelihood, 1e-9)


def test_gauss_newton_converges_where_full_steps_overshoot() -> None:
    # A minimal sample whose re-solves end where the residuals curve the cost more
    # than the normal matrix does, so full Gauss-Newton steps oscillate and grow.
    scene = SimilarityScene.generate(
        9, seed=11, horizontal_sigma=0.01, vertical_sigma=0.01
    )
    deviations = np.full((9, 3), 0.01)
    deviations[2:7, 2] = np.inf
    deviations[7:, :2] = np.inf
    target = scene.target.copy()
    target[2:7, 2] += 500.0
    target[7:, :2] -= 500.0
    pairs = PointCorrespondences.with_standard_deviations(
        scene.source, target, deviations
    ).subset(np.array([5, 0, 6, 8]))
    _, is_valid, is_converged = ClosedFormSimilarityEstimator().solve_batch(
        pairs.source[np.newaxis],
        pairs.target[np.newaxis],
        pairs.weights[np.newaxis],
        AlignmentConstraints(),
        pairs.imputation_matrices[np.newaxis],
    )
    assert bool(is_valid.all())
    assert bool(is_converged.all())


def test_gauss_newton_batch_matches_single_fits() -> None:
    scenes = [
        SimilarityScene.generate(
            8, seed=seed, horizontal_sigma=0.02, vertical_sigma=0.1
        )
        for seed in range(40, 44)
    ]
    starts = [
        perturbed(scene.truth, np.full(7, 1e-3 * (index + 1)))
        for index, scene in enumerate(scenes)
    ]
    refined, is_determined, is_converged = GaussNewtonSimilarityRefiner().refine(
        np.stack([scene.source for scene in scenes]),
        np.stack([scene.target for scene in scenes]),
        np.stack([scene.information for scene in scenes]),
        Similarities(
            np.array([start.scale for start in starts]),
            np.stack([start.rotation for start in starts]),
            np.stack([start.translation for start in starts]),
        ),
        AlignmentConstraints(),
    )
    assert bool(is_determined.all())
    assert bool(is_converged.all())
    for index, scene in enumerate(scenes):
        assert_same(
            refined.similarity(index),
            MahalanobisSimilarityEstimator().solve(
                scene.correspondences, AlignmentConstraints()
            ),
        )


def test_gauss_newton_with_zero_iterations_judges_the_starts() -> None:
    scene = SimilarityScene.generate(
        8, seed=45, horizontal_sigma=0.02, vertical_sigma=0.1
    )
    optimum = MahalanobisSimilarityEstimator().solve(
        scene.correspondences, AlignmentConstraints()
    )
    away = perturbed(optimum, np.full(7, 1e-4))
    heights_only = scene.information.copy()
    heights_only[:, :2, :] = 0.0
    heights_only[:, :, :2] = 0.0
    starts = [optimum, away, optimum]
    refined, is_determined, is_converged = GaussNewtonSimilarityRefiner(
        max_iterations=0
    ).refine(
        np.stack([scene.source] * 3),
        np.stack([scene.target] * 3),
        np.stack([scene.information, scene.information, heights_only]),
        Similarities(
            np.array([start.scale for start in starts]),
            np.stack([start.rotation for start in starts]),
            np.stack([start.translation for start in starts]),
        ),
        AlignmentConstraints(),
    )
    np.testing.assert_array_equal(is_determined, [True, True, False])
    np.testing.assert_array_equal(is_converged, [True, False, False])
    assert_same(refined.similarity(1), away, 1e-12)


def test_result_reports_redundancy_and_variance_factor() -> None:
    scene = SimilarityScene.generate(
        400, seed=26, horizontal_sigma=0.1, vertical_sigma=0.3
    )
    deviations = np.tile([0.1, 0.1, 0.3], (400, 1))
    deviations[:100, 2] = np.inf
    correspondences = PointCorrespondences.with_standard_deviations(
        scene.source, scene.target, deviations
    )
    result = SimilarityAligner().align(correspondences)
    assert result.observation_count == 3 * 400 - 100
    assert result.degrees_of_freedom == 7
    assert result.redundancy == 3 * 400 - 100 - 7
    assert result.variance_factor == pytest.approx(1.0, abs=0.15)
    optimistic = PointCorrespondences.with_standard_deviations(
        scene.source, scene.target, 0.5 * deviations
    )
    assert SimilarityAligner().align(optimistic).variance_factor == pytest.approx(
        4.0, rel=0.15
    )
    constrained = SimilarityAligner(
        constraints=AlignmentConstraints(
            rotation=RotationConstraint.VERTICAL_AXIS, scale=ScaleConstraint.FIXED
        )
    )
    assert constrained.align(correspondences).degrees_of_freedom == 4
    shift_only = SimilarityAligner(
        constraints=AlignmentConstraints(
            rotation=RotationConstraint.FIXED, scale=ScaleConstraint.FIXED
        )
    )
    exact = shift_only.align(
        PointCorrespondences.unweighted(scene.source[:1], scene.target[:1])
    )
    assert exact.redundancy == 0
    assert math.isnan(exact.variance_factor)


def test_result_covariance_matches_the_spread_of_estimates() -> None:
    generator = np.random.default_rng(27)
    scene = SimilarityScene.generate(15, seed=27)
    sigmas = np.array([0.2, 0.2, 0.6])
    deviations = np.broadcast_to(sigmas, (15, 3))
    deviations_from_truth: list[Float64Array] = []
    covariance = np.zeros((7, 7))
    for _ in range(250):
        target = scene.target + generator.normal(size=(15, 3)) * sigmas
        result = SimilarityAligner().align(
            PointCorrespondences.with_standard_deviations(
                scene.source, target, deviations
            )
        )
        assert result.covariance is not None
        covariance = result.covariance
        estimate = result.similarity
        rotation_error = estimate.rotation @ scene.truth.rotation.T
        angle = RotationVector.from_rotation(RotationMatrix(value=rotation_error))
        deviations_from_truth.append(
            np.concatenate(
                [
                    np.asarray(angle.value, dtype=np.float64),
                    [math.log(estimate.scale / scene.truth.scale)],
                    estimate.apply(result.reference_point[np.newaxis])[0]
                    - scene.truth.apply(result.reference_point[np.newaxis])[0],
                ]
            )
        )
    empirical = np.cov(np.array(deviations_from_truth).T)
    np.testing.assert_allclose(
        np.diagonal(empirical), np.diagonal(covariance), rtol=0.3
    )


def test_correspondences_concatenate() -> None:
    scene = SimilarityScene.generate(5, seed=28)
    first = PointCorrespondences.unweighted(scene.source[:2], scene.target[:2])
    second = PointCorrespondences.with_standard_deviations(
        scene.source[2:], scene.target[2:], np.full(3, 2.0)
    )
    joined = PointCorrespondences.concatenate([first, second])
    np.testing.assert_array_equal(joined.source, scene.source)
    np.testing.assert_array_equal(joined.target, scene.target)
    np.testing.assert_allclose(joined.weights, [1.0, 1.0, 0.25, 0.25, 0.25])
    assert PointCorrespondences.concatenate([]).count == 0


def partial_scene(
    seed: int, placeholder: float
) -> tuple[SimilarityScene, PointCorrespondences]:
    """Two full points, five without height, and two heights without position."""
    scene = SimilarityScene.generate(9, seed=seed)
    deviations = np.full((9, 3), 0.01)
    deviations[2:7, 2] = np.inf
    deviations[7:, :2] = np.inf
    target = scene.truth.apply(scene.source)
    target[2:7, 2] += placeholder
    target[7:, :2] -= placeholder
    return scene, PointCorrespondences.with_standard_deviations(
        scene.source, target, deviations
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("placeholder", [0.0, 500.0])
def test_partial_targets_that_determine_the_transform_are_solved(
    solver: SimilarityEstimator, placeholder: float
) -> None:
    scene, correspondences = partial_scene(29, placeholder)
    estimate = solver.solve(correspondences, AlignmentConstraints())
    assert_same(estimate, scene.truth, 1e-7)


def test_two_full_and_horizontal_only_pairs_are_solved() -> None:
    scene, correspondences = partial_scene(30, 80.0)
    pairs = correspondences.subset(np.arange(7))
    assert_same(
        MahalanobisSimilarityEstimator().solve(pairs, AlignmentConstraints()),
        scene.truth,
        1e-7,
    )
    result = SimilarityAligner(robust=RobustAlignmentParameters()).align(pairs)
    assert bool(result.is_inlier.all())
    assert_same(result.similarity, scene.truth, 1e-7)


def flat_site_with_scarce_heights() -> tuple[Similarity, PointCorrespondences]:
    """Six points of a flat site, heights known at two of them."""
    generator = np.random.default_rng(33)
    source = np.column_stack(
        [generator.uniform(-150.0, 150.0, (6, 2)), generator.uniform(0.0, 20.0, 6)]
    )
    truth = SimilarityScene.generate(3, seed=34).truth
    target = truth.apply(source)
    target[2:, 2] += 50.0
    deviations = np.full((6, 3), 0.01)
    deviations[2:, 2] = np.inf
    return truth, PointCorrespondences.with_standard_deviations(
        source, target, deviations
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_scarce_heights_of_a_flat_site_are_solved(solver: SimilarityEstimator) -> None:
    # The tilt of a flat site rests on two heights: plain imputation crawls here.
    truth, pairs = flat_site_with_scarce_heights()
    assert_same(solver.solve(pairs, AlignmentConstraints()), truth, 1e-7)


@pytest.mark.parametrize("solver", SOLVERS)
def test_placeholders_of_unmeasured_heights_do_not_matter(
    solver: SimilarityEstimator,
) -> None:
    # Heights far off the site once sent the start, and the fit, to a wrong basin.
    generator = np.random.default_rng(1)
    truth = Similarity(
        scale=2.0,
        rotation=np.asarray(RotationMatrix.random(generator).value, dtype=np.float64),
        translation=np.array([10.0, 20.0, 30.0]),
    )
    source = generator.normal(0.0, 50.0, (12, 3))
    deviations = np.full((12, 3), 0.02)
    deviations[:, 2] = 0.05
    deviations[6:, 2] = np.inf
    target = truth.apply(source) + generator.normal(0.0, 0.02, (12, 3))
    estimates: list[Similarity] = []
    for _ in range(20):
        target[6:, 2] = generator.normal(0.0, 1000.0, 6)
        estimates.append(
            solver.solve(
                PointCorrespondences.with_standard_deviations(
                    source, target, deviations
                ),
                AlignmentConstraints(),
            )
        )
    for estimate in estimates[1:]:
        assert_same(estimate, estimates[0], 1e-8)
    errors = estimates[0].apply(source) - truth.apply(source)
    assert np.max(np.abs(errors)) < 1.0


@pytest.mark.parametrize("height_sigma", [1e3, 1e5, np.inf])
def test_weakly_measured_directions_act_like_unmeasured_ones(
    height_sigma: float,
) -> None:
    scene = SimilarityScene.generate(10, seed=37)
    generator = np.random.default_rng(38)
    target = scene.truth.apply(scene.source) + generator.normal(0.0, 0.5, (10, 3))
    target[3:, 2] += 500.0
    deviations = np.ones((10, 3))
    deviations[3:, 2] = height_sigma
    pairs = PointCorrespondences.with_standard_deviations(
        scene.source, target, deviations
    )
    closed = ClosedFormSimilarityEstimator().solve(pairs, AlignmentConstraints())
    maximum_likelihood = MahalanobisSimilarityEstimator().solve(
        pairs, AlignmentConstraints()
    )
    assert_same(closed, maximum_likelihood, 1e-8)
    errors = closed.apply(scene.source) - scene.truth.apply(scene.source)
    assert np.max(np.abs(errors)) < 5.0


def test_partial_targets_are_robustly_aligned() -> None:
    scene, correspondences = partial_scene(31, 40.0)
    target = correspondences.target.copy()
    target[3, :2] += 30.0  # a wrong fix
    corrupted = PointCorrespondences(
        correspondences.source, target, correspondences.information
    )
    result = SimilarityAligner(robust=RobustAlignmentParameters()).align(corrupted)
    np.testing.assert_array_equal(result.is_inlier, np.not_equal(np.arange(9), 3))
    assert_same(result.similarity, scene.truth, 1e-7)
    assert result.observation_count == 6 + 8 + 2


def test_convergence_does_not_depend_on_the_unit() -> None:
    scene = SimilarityScene.generate(
        15, seed=32, horizontal_sigma=0.02, vertical_sigma=0.05
    )
    estimates: list[Similarity] = []
    for unit in (1.0, 1e-3, 1e3):
        scaled = PointCorrespondences(
            scene.source,
            scene.target * unit,
            scene.information / unit**2,
        )
        estimates.append(
            MahalanobisSimilarityEstimator().solve(scaled, AlignmentConstraints())
        )
    for unit, estimate in zip((1e-3, 1e3), estimates[1:], strict=True):
        assert estimate.scale == pytest.approx(estimates[0].scale * unit, rel=1e-10)
        np.testing.assert_allclose(
            estimate.translation, estimates[0].translation * unit, rtol=1e-9
        )


def test_point_covariances_match_the_spread_of_transformed_points() -> None:
    generator = np.random.default_rng(35)
    scene = SimilarityScene.generate(12, seed=35)
    sigmas = np.array([0.1, 0.1, 0.3])
    points = np.array([[0.0, 0.0, 0.0], [40.0, -30.0, 5.0]])
    transformed: list[Float64Array] = []
    predicted = np.zeros((2, 3, 3))
    for _ in range(250):
        target = scene.target + generator.normal(size=(12, 3)) * sigmas
        result = SimilarityAligner().align(
            PointCorrespondences.with_standard_deviations(
                scene.source, target, np.broadcast_to(sigmas, (12, 3))
            )
        )
        covariances = result.point_covariances(points)
        assert covariances is not None
        predicted = covariances
        transformed.append(result.similarity.apply(points))
    spread = np.array(transformed) - scene.truth.apply(points)
    empirical: Float64Array = np.var(spread, axis=0, ddof=1)
    variances: Float64Array = np.diagonal(predicted, axis1=1, axis2=2)
    np.testing.assert_allclose(empirical, variances, rtol=0.3)
    # Far from the pairs, errors of rotation and scale are amplified.
    totals: Float64Array = np.sum(variances, axis=1)
    assert bool(np.all(np.greater(totals[1:], 2.0 * totals[:1])))
    with pytest.raises(ValueError, match="shape"):
        _ = (
            SimilarityAligner()
            .align(scene.correspondences)
            .point_covariances(np.zeros(3))
        )


@pytest.mark.parametrize("spread", [50.0, 5.0, 1.0])
def test_precision_of_earth_centred_sites_matches_a_local_frame(spread: float) -> None:
    generator = np.random.default_rng(43)
    centre = np.array([-3.9e6, 3.3e6, 3.7e6])
    local = generator.normal(0.0, spread, (10, 3))
    target = local + generator.normal(0.0, 0.01, (10, 3))
    sigmas = np.full(10, 0.01)
    results = [
        SimilarityAligner().align(
            PointCorrespondences.with_standard_deviations(
                local + offset, target + offset, sigmas
            )
        )
        for offset in (np.zeros(3), centre)
    ]
    covariances = [
        result.point_covariances(points)
        for result, points in zip(results, (local, local + centre), strict=True)
    ]
    assert covariances[0] is not None
    assert covariances[1] is not None
    np.testing.assert_allclose(covariances[1], covariances[0], rtol=1e-6, atol=1e-16)


def test_result_covariance_follows_the_estimator_condition_limit() -> None:
    scene = SimilarityScene.generate(
        6, seed=33, horizontal_sigma=0.05, vertical_sigma=0.05
    )
    closed = SimilarityAligner(estimator=SimilarityMethod.CLOSED_FORM.build())
    assert closed.align(scene.correspondences).covariance is not None
    strict = SimilarityAligner(
        estimator=ClosedFormSimilarityEstimator(condition_limit=1.0 + 1e-9),
    )
    assert strict.align(scene.correspondences).covariance is None


def turned(vectors: Float64Array) -> Float64Array:
    """Return the matrices (N, 3, 3) of rotation vectors (N, 3)."""
    return np.asarray(RotationVectors(value=vectors).rotation_matrix, dtype=np.float64)


@pytest.mark.parametrize("seed", [82, 131, 331, 334])
def test_horizontal_and_height_points_do_not_end_at_the_mirrored_tilt(
    seed: int,
) -> None:
    """Three positions without height and three heights reach the exact fit."""
    generator = np.random.default_rng(seed)
    target = np.concatenate(
        [
            generator.uniform(-100.0, 100.0, (6, 2)),
            generator.uniform(0.0, 20.0, (6, 1)),
        ],
        axis=1,
    )
    turn = turned(generator.normal(size=(1, 3)))
    source = (target - np.array([10.0, 20.0, 30.0])) @ turn[0, :] / 2.0
    deviations = np.full((6, 3), 0.02)
    deviations[:3, 2] = np.inf
    deviations[3:, :2] = np.inf
    result = SimilarityAligner().align(
        PointCorrespondences.with_standard_deviations(source, target, deviations)
    )
    assert result.similarity.scale == pytest.approx(2.0, rel=1e-6)
    np.testing.assert_allclose(result.normalized_errors, 0.0, atol=1e-3)


def test_a_fit_about_a_fixed_axis_reaches_the_lowest_minimum() -> None:
    # Each target measures one direction only, which can leave two turns about the
    # axis that are minima.
    axis = np.array([0.0, 0.0, 1.0])
    constraints = AlignmentConstraints(rotation=RotationConstraint.VERTICAL_AXIS)
    refiner = GaussNewtonSimilarityRefiner()
    turns = turned(np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)[:, None] * axis)
    for seed in range(150):
        generator = np.random.default_rng(seed)
        target = generator.uniform(-100.0, 100.0, (6, 3)) * np.array([1.0, 1.0, 0.1])
        directions = generator.normal(size=(6, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        information = 2500.0 * directions[:, :, np.newaxis] * directions[:, np.newaxis]
        turn = turned(generator.uniform(-3.0, 3.0, (1, 1)) * axis)[0, :]
        pairs = PointCorrespondences(
            (target - 5.0) @ turn / 2.0,
            target + generator.normal(0.0, 0.02, (6, 3)),
            information,
        )
        found = ClosedFormSimilarityEstimator().solve(pairs, constraints)
        shape = (len(turns), 6, 3)
        starts = Similarities(
            np.full(len(turns), 2.0),
            turns,
            np.mean(pairs.target, axis=0) - 2.0 * turns @ np.mean(pairs.source, axis=0),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            others, is_determined, is_converged = refiner.refine(
                np.broadcast_to(pairs.source, shape),
                np.broadcast_to(pairs.target, shape),
                np.broadcast_to(information, (*shape, 3)),
                starts,
                constraints,
            )
        candidates = [found] + [
            others.similarity(index)
            for index in range(len(turns))
            if is_determined[index] and is_converged[index]
        ]
        costs = [
            float(
                np.sum(
                    pairs.squared_mahalanobis(
                        candidate.apply(pairs.source) - pairs.target
                    )
                )
            )
            for candidate in candidates
        ]
        assert costs[0] <= min(costs) * (1.0 + 1e-6) + 1e-6
