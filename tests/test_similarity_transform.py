import numpy as np
import pytest

from multi_view_geometry import Similarities, Similarity

from .similarity_scene import SimilarityScene
from .world_points import WorldPoints


def test_inverse_and_composition() -> None:
    truth = SimilarityScene.generate(5, seed=1).truth
    points = np.random.default_rng(2).normal(size=(5, 3))
    np.testing.assert_allclose(
        truth.inverse.apply(truth.apply(points)), points, atol=1e-10
    )
    composed = truth @ truth.inverse
    np.testing.assert_allclose(composed.apply(points), points, atol=1e-10)
    homogeneous = np.column_stack([points, np.ones(5)]) @ truth.matrix.T
    np.testing.assert_allclose(homogeneous[:, :3], truth.apply(points))
    np.testing.assert_allclose(Similarity.identity().apply(points), points)


def test_batch_round_trips_parameters() -> None:
    truth = SimilarityScene.generate(5, seed=3).truth
    batch = Similarities.from_parameters(Similarities.from_similarity(truth).parameters)
    points = np.random.default_rng(4).normal(size=(6, 3))
    np.testing.assert_allclose(batch.apply(points), truth.apply(points)[np.newaxis])
    assert batch.similarity(0).scale == pytest.approx(truth.scale)


def test_posed_objects_move_with_the_world() -> None:
    truth = SimilarityScene.generate(5, seed=5).truth
    points = np.random.default_rng(6).uniform(-1.0, 1.0, (10, 3))
    moved = truth.transform_camera(WorldPoints(points))
    np.testing.assert_allclose(moved.points, truth.apply(points), atol=1e-12)


@pytest.mark.parametrize(
    ("scale", "rotation", "translation"),
    [
        (0.0, np.eye(3), np.zeros(3)),
        (float("inf"), np.eye(3), np.zeros(3)),
        (1.0, 2.0 * np.eye(3), np.zeros(3)),
        (1.0, -np.eye(3), np.zeros(3)),
        (1.0, np.eye(3), np.zeros(2)),
        (1.0, np.eye(3), np.array([0.0, np.nan, 0.0])),
    ],
)
def test_invalid_similarity_raises(
    scale: float, rotation: np.ndarray, translation: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        _ = Similarity(scale, rotation, translation)
