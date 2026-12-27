import numpy as np
import pytest

from multi_view_geometry import GraphEdges
from multi_view_geometry.measurement_index_validator import MeasurementIndexValidator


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


def test_graph_properties_are_cached_and_read_only() -> None:
    graph = GraphEdges(np.array([[0, 1], [1, 2], [4, 5]]), 7)
    assert graph.component_indices is graph.component_indices
    assert graph.degrees is graph.degrees
    np.testing.assert_array_equal(graph.component_roots, [0, 4])
    for array in (graph.degrees, graph.component_indices, graph.component_roots):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 3


def test_measurement_indices_are_validated() -> None:
    np.testing.assert_array_equal(
        MeasurementIndexValidator.validated([2, 0], "indices", 3), [2, 0]
    )
    with pytest.raises(ValueError, match="must lie in"):
        _ = MeasurementIndexValidator.validated([3], "indices", 3)
