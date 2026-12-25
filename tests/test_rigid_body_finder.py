import math
from typing import cast

import numpy as np
import pytest

from multi_view_geometry.global_positioning import RigidBodyFinder
from tests.conftest import unit


def _find(
    positions: np.ndarray, pairs: list[tuple[int, int]]
) -> tuple[list[set[int]], np.ndarray]:
    edges = np.array(pairs)
    bodies = RigidBodyFinder().find(
        len(positions),
        edges[:, 0],
        edges[:, 1],
        unit(positions[edges[:, 1]] - positions[edges[:, 0]]),
    )
    nodes = cast("list[int]", bodies.nodes.tolist())
    offsets = cast("list[int]", bodies.offsets.tolist())
    members = [set(nodes[start:end]) for start, end in zip(offsets[:-1], offsets[1:])]
    return (members, bodies.is_covered)


def test_triangle_strips_grow_into_one_body() -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [2.0, 0.0, 0.0], [3.0, 0.1, 0.0]]
    )
    members, is_covered = _find(positions, [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3)])
    assert members == [{0, 1, 2, 3}]
    assert np.all(is_covered)


def test_collinear_triangles_form_no_body() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    members, is_covered = _find(positions, [(0, 1), (1, 2), (0, 2)])
    assert members == []
    assert not np.any(is_covered)


@pytest.mark.parametrize("height", [1.0, 0.0])
def test_quadrilaterals_are_bodies_unless_coplanar(height: float) -> None:
    # Two cameras and two points, each point seen by both cameras.
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 2.0, 0.0], [0.6, 1.5, height]]
    )
    members, _ = _find(positions, [(0, 2), (1, 2), (0, 3), (1, 3)])
    assert members == ([{0, 1, 2, 3}] if height else [])


def test_bodies_sharing_one_node_stay_apart_and_two_join() -> None:
    angles = np.radians([0.0, 120.0, 240.0])
    triangle = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(3)])
    positions = np.concatenate([triangle, triangle[1:] + np.array([3.0, 0.0, 1.0])])
    pairs = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)]
    members, _ = _find(positions, pairs)
    assert sorted(map(sorted, members)) == [[0, 1, 2], [2, 3, 4]]
    joined, is_covered = _find(positions, [*pairs, (1, 3)])
    assert joined == [{0, 1, 2, 3, 4}]
    assert np.all(is_covered)


def test_invalid_angle_is_rejected() -> None:
    with pytest.raises(ValueError, match="minimum_angle"):
        _ = RigidBodyFinder(minimum_angle=0.5 * math.pi)
