import numpy as np
import numpy.typing as npt
import pytest
from sample_consensus import ConsensusEvaluator, ConsensusSampling, TerminationCriterion
from scipy import special

from multi_view_geometry import (
    AlignmentConstraints,
    AlignmentDistance,
    CorrespondenceRows,
    PointCorrespondences,
    RobustAlignmentParameters,
    RotationConstraint,
    ScaleConstraint,
    SimilarityAligner,
    SimilarityResidualCalculator,
    SimilaritySolver,
)

from .similarity_scene import SimilarityScene


def corrupted(
    scene: SimilarityScene, ratio: float, seed: int
) -> tuple[PointCorrespondences, np.ndarray]:
    generator = np.random.default_rng(seed)
    count = len(scene.source)
    is_outlier = generator.random(count) < ratio
    target = scene.target.copy()
    target[is_outlier] += generator.normal(scale=50.0, size=(int(is_outlier.sum()), 3))
    return PointCorrespondences(scene.source, target, scene.information), is_outlier


@pytest.mark.parametrize("evaluator", list(ConsensusEvaluator))
def test_robust_alignment_rejects_gross_errors(evaluator: ConsensusEvaluator) -> None:
    scene = SimilarityScene.generate(
        60, seed=1, horizontal_sigma=0.05, vertical_sigma=0.1
    )
    ratio = 0.3 if evaluator is ConsensusEvaluator.LMEDS else 0.5
    correspondences, is_outlier = corrupted(scene, ratio, seed=2)
    robust = SimilarityAligner(robust=RobustAlignmentParameters(evaluator=evaluator))
    result = robust.align(correspondences)
    errors = result.similarity.apply(scene.source) - scene.truth.apply(scene.source)
    assert float(np.max(np.linalg.norm(errors, axis=1))) < 0.2
    assert not np.any(result.is_inlier & is_outlier)
    assert result.inlier_count >= 0.9 * int(np.count_nonzero(~is_outlier))
    plain = SimilarityAligner().align(correspondences)
    plain_errors = plain.similarity.apply(scene.source) - scene.truth.apply(
        scene.source
    )
    assert float(np.max(np.linalg.norm(plain_errors, axis=1))) > 1.0


def test_euclidean_residual_and_prosac_sampling() -> None:
    scene = SimilarityScene.generate(
        40, seed=3, horizontal_sigma=0.05, vertical_sigma=0.05
    )
    correspondences, is_outlier = corrupted(scene, 0.4, seed=4)
    parameters = RobustAlignmentParameters(
        distance=AlignmentDistance.EUCLIDEAN,
        threshold=0.3,
        sampling=ConsensusSampling.PROSAC,
    )
    result = SimilarityAligner(robust=parameters).align(correspondences)
    assert not np.any(result.is_inlier & is_outlier)
    assert not ConsensusEvaluator.LMEDS.is_threshold_used


@pytest.mark.parametrize(
    "constraints",
    [
        AlignmentConstraints(rotation=RotationConstraint.VERTICAL_AXIS),
        AlignmentConstraints(
            rotation=RotationConstraint.FIXED, scale=ScaleConstraint.FIXED
        ),
    ],
)
def test_constrained_robust_alignment(constraints: AlignmentConstraints) -> None:
    scene = SimilarityScene.generate(
        30, seed=5, horizontal_sigma=0.05, vertical_sigma=0.05, is_yaw_only=True
    )
    if constraints.rotation is RotationConstraint.FIXED:
        constraints = AlignmentConstraints(
            rotation=RotationConstraint.FIXED,
            scale=ScaleConstraint.FIXED,
            fixed_rotation=scene.truth.rotation,
            fixed_scale=scene.truth.scale,
        )
    correspondences, is_outlier = corrupted(scene, 0.4, seed=6)
    result = SimilarityAligner(
        constraints=constraints, robust=RobustAlignmentParameters()
    ).align(correspondences)
    assert not np.any(result.is_inlier & is_outlier)
    np.testing.assert_allclose(
        result.similarity.rotation, scene.truth.rotation, atol=1e-2
    )


def test_results_are_deterministic_for_a_seed() -> None:
    scene = SimilarityScene.generate(
        40, seed=7, horizontal_sigma=0.05, vertical_sigma=0.05
    )
    correspondences, _ = corrupted(scene, 0.3, seed=8)
    aligner = SimilarityAligner(robust=RobustAlignmentParameters(seed=3))
    first, second = aligner.align(correspondences), aligner.align(correspondences)
    np.testing.assert_array_equal(first.is_inlier, second.is_inlier)
    np.testing.assert_array_equal(
        first.similarity.translation, second.similarity.translation
    )


def test_rows_whiten_by_the_information() -> None:
    scene = SimilarityScene.generate(
        5, seed=9, horizontal_sigma=0.1, vertical_sigma=0.7
    )
    rows = CorrespondenceRows.pack(scene.correspondences)
    whitening = CorrespondenceRows.whitening(rows)
    np.testing.assert_allclose(
        np.swapaxes(whitening, 1, 2) @ whitening, scene.information
    )
    np.testing.assert_allclose(CorrespondenceRows.source(rows), scene.source)
    np.testing.assert_allclose(CorrespondenceRows.target(rows), scene.target)


def test_screening_rejects_degenerate_samples() -> None:
    solver = SimilaritySolver()
    line = np.outer(np.arange(3.0), [1.0, 1.0, 0.0])
    triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rows = CorrespondenceRows.pack(
        PointCorrespondences.unweighted(
            np.concatenate([line, triangle]), np.concatenate([line, triangle])
        )
    )
    samples = np.stack([rows[:3], rows[3:]])
    np.testing.assert_array_equal(solver.screen_samples(samples), [False, True])
    vertical = SimilaritySolver(
        AlignmentConstraints(rotation=RotationConstraint.VERTICAL_AXIS)
    )
    column = CorrespondenceRows.pack(
        PointCorrespondences.unweighted(
            np.outer([0.0, 1.0], [0.0, 0.0, 1.0]), np.outer([0.0, 1.0], [0.0, 0.0, 1.0])
        )
    )
    np.testing.assert_array_equal(vertical.screen_samples(column[np.newaxis]), [False])
    assert solver.solve_weighted(rows[:2], np.ones(2)) is None


def test_degenerate_or_too_few_pairs_raise() -> None:
    line = np.outer(np.arange(6.0), [1.0, 2.0, 3.0])
    robust = SimilarityAligner(
        robust=RobustAlignmentParameters(
            termination=TerminationCriterion(max_iterations=50)
        )
    )
    with pytest.raises(ValueError, match="determines"):
        _ = robust.align(PointCorrespondences.unweighted(line, line))
    with pytest.raises(ValueError, match="at least"):
        _ = robust.align(PointCorrespondences.unweighted(line[:2], line[:2]))
    with pytest.raises(ValueError, match="threshold"):
        _ = RobustAlignmentParameters(threshold=0.0)


def test_samples_whose_information_leaves_the_transform_free_give_no_hypothesis() -> (
    None
):
    scene = SimilarityScene.generate(7, seed=41)
    heights_only = np.full((7, 3), np.inf)
    heights_only[:, 2] = 0.01
    horizontal = np.full((7, 3), 0.01)
    horizontal[:5, 2] = np.inf
    solver = SimilaritySolver()
    samples = np.stack(
        [
            CorrespondenceRows.pack(
                PointCorrespondences.with_standard_deviations(
                    scene.source, scene.target, deviations
                )
            )
            for deviations in (heights_only, horizontal)
        ]
    )
    assert bool(np.all(solver.screen_samples(samples)))
    hypotheses = solver.solve_minimal(samples)
    assert len(hypotheses) == 1
    np.testing.assert_allclose(
        solver.to_model(hypotheses.reshape(-1)).apply(scene.source),
        scene.target,
        atol=1e-6,
    )


def test_partial_targets_are_scored_with_the_tail_probability_of_three_dimensions() -> (
    None
):
    source = np.zeros((3, 3))
    target = np.zeros((3, 3))
    target[:, 0] = 3.0
    deviations = np.ones((3, 3))
    deviations[1, 2] = np.inf
    deviations[2, 1:] = np.inf
    rows = CorrespondenceRows.pack(
        PointCorrespondences.with_standard_deviations(source, target, deviations)
    )
    identity = np.concatenate([[1.0], np.eye(3).reshape(-1), np.zeros(3)])
    distances = SimilarityResidualCalculator().calculate(identity[np.newaxis], rows)
    squared_halves: npt.NDArray[np.float64] = 0.5 * distances.reshape(-1) ** 2
    tail = [special.gammaincc(0.5 * count, 4.5) for count in (3.0, 2.0, 1.0)]
    np.testing.assert_allclose(special.gammaincc(1.5, squared_halves), tail, rtol=1e-10)
    assert distances[0, 0] == pytest.approx(3.0)
    euclidean = SimilarityResidualCalculator(AlignmentDistance.EUCLIDEAN)
    np.testing.assert_allclose(euclidean.calculate(identity[np.newaxis], rows), 3.0)
