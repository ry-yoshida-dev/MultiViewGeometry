import numpy as np
import pytest
from array_type import Float64Array

from multi_view_geometry import PointRays, RayPairs, ViewRays


def test_rays_are_scaled_to_unit_length() -> None:
    pairs = RayPairs(np.array([[0.0, 0.0, 2.0]]), np.array([[3.0, 4.0, 0.0]]))
    np.testing.assert_allclose(pairs.rows, [[0.0, 0.0, 1.0, 0.6, 0.8, 0.0]])
    assert pairs.count == 1
    assert not pairs.first.flags.writeable
    point_rays = PointRays(np.array([[0.0, 2.0, 0.0]]), np.array([[5.0, 6.0, 7.0]]))
    np.testing.assert_allclose(point_rays.rows, [[0.0, 1.0, 0.0, 5.0, 6.0, 7.0]])
    view_rays = ViewRays(np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 0.0, -4.0]]))
    np.testing.assert_allclose(view_rays.rows, [[1.0, 2.0, 3.0, 0.0, 0.0, -1.0]])


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (np.zeros((2, 2)), np.ones((2, 3)), "shape"),
        (np.ones((2, 3)), np.ones((3, 3)), "rows to match"),
        (np.zeros((1, 3)), np.ones((1, 3)), "zero"),
        (np.full((1, 3), np.nan), np.ones((1, 3)), "finite"),
    ],
)
def test_ray_pairs_reject_invalid_rays(
    first: Float64Array, second: Float64Array, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = RayPairs(first, second)


def test_point_rays_and_view_rays_reject_invalid_input() -> None:
    with pytest.raises(ValueError, match="points"):
        _ = PointRays(np.ones((2, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError, match="directions"):
        _ = ViewRays(np.ones((1, 3)), np.zeros((1, 3)))
