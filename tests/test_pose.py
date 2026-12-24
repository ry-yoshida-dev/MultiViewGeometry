import numpy as np
import pytest
from rotation import RotationMatrix

from multi_view_geometry import Pose


@pytest.fixture
def pose() -> Pose:
    rotation = RotationMatrix.random(np.random.default_rng(0))
    return Pose(rotation=rotation, translation=np.array([1.0, -2.0, 3.0]))


def test_apply_and_center(pose: Pose) -> None:
    points = np.random.default_rng(1).normal(size=(5, 3))
    expected = points @ pose.rotation_matrix.T + pose.translation
    np.testing.assert_allclose(pose.apply(points), expected)
    np.testing.assert_allclose(
        pose.apply(pose.center[np.newaxis]), np.zeros((1, 3)), atol=1e-12
    )


def test_inverse_undoes_the_pose(pose: Pose) -> None:
    points = np.random.default_rng(2).normal(size=(5, 3))
    np.testing.assert_allclose(pose.inverse.apply(pose.apply(points)), points)


def test_parameters_round_trip(pose: Pose) -> None:
    restored = Pose.from_parameters(pose.parameters)
    np.testing.assert_allclose(restored.rotation_matrix, pose.rotation_matrix)
    np.testing.assert_allclose(restored.translation, pose.translation)
    assert not pose.translation.flags.writeable


def test_pose_rejects_invalid_translation() -> None:
    rotation = RotationMatrix(value=np.eye(3))
    with pytest.raises(ValueError, match="shape"):
        _ = Pose(rotation=rotation, translation=np.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        _ = Pose(rotation=rotation, translation=np.array([0.0, np.inf, 0.0]))
