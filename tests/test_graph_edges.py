import numpy as np
import pytest

from multi_view_geometry import GraphEdges


def test_components_are_numbered_by_their_smallest_node() -> None:
    edges = GraphEdges(np.array([[5, 6], [0, 2], [2, 3], [6, 7]]), 9)
    np.testing.assert_array_equal(
        edges.component_indices, [0, -1, 0, 0, -1, 1, 1, 1, -1]
    )
    np.testing.assert_array_equal(edges.component_roots, [0, 5])
    np.testing.assert_array_equal(edges.degrees, [1, 0, 2, 1, 0, 1, 2, 1, 0])


def test_repeated_edges_add_up_in_the_adjacency() -> None:
    edges = GraphEdges(np.array([[0, 1], [1, 0]]), 2)
    np.testing.assert_array_equal(edges.adjacency().toarray(), [[0, 2], [2, 0]])


def test_empty_edges_have_no_components() -> None:
    edges = GraphEdges(np.zeros((0, 2), dtype=np.int64), 3)
    np.testing.assert_array_equal(edges.component_indices, [-1, -1, -1])
    assert edges.component_roots.shape == (0,)


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([[0, 0]], "different"),
        ([[0, 4]], "lie in"),
        ([0, 1], "shape"),
        ([[0.5, 1]], "integers"),
    ],
)
def test_invalid_edges_are_rejected(pairs: list[object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ = GraphEdges(np.asarray(pairs), 4)
