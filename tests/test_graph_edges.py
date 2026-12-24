import numpy as np
import pytest
import scipy.sparse as sparse

from multi_view_geometry import GraphEdges, LinearSolver
from multi_view_geometry.linear_solver import ALWAYS_DENSE_SIZE, DENSE_ENVELOPE_FRACTION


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


@pytest.mark.parametrize("size", [50, ALWAYS_DENSE_SIZE + 100])
@pytest.mark.parametrize("solver", list(LinearSolver))
def test_solvers_match_on_a_grounded_chain(size: int, solver: LinearSolver) -> None:
    # A chain Laplacian with its first node grounded: tridiagonal and positive definite.
    diagonal = np.full(size, 2.0)
    diagonal[-1] = 1.0
    nodes = np.arange(size)
    rows = np.concatenate([nodes, nodes[:-1], nodes[1:]])
    columns = np.concatenate([nodes, nodes[1:], nodes[:-1]])
    values = np.concatenate([diagonal, -np.ones(2 * (size - 1))])
    matrix = sparse.csr_array((values, (rows, columns)), shape=(size, size))
    right_hand_sides = np.random.default_rng(0).normal(size=(size, 2))
    solutions = solver.solve(matrix, right_hand_sides)
    products = np.asarray(matrix @ solutions, dtype=np.float64)
    np.testing.assert_allclose(products, right_hand_sides, atol=1e-6)
    assert solver.is_exact is (solver is LinearSolver.DIRECT)


def test_a_semidefinite_matrix_gets_a_least_squares_solution() -> None:
    matrix = sparse.csr_array(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    solution = LinearSolver.DIRECT.solve(matrix, np.array([[1.0], [-1.0]]))
    np.testing.assert_allclose(solution, [[0.5], [-0.5]])


def test_envelope_separates_chains_from_random_graphs() -> None:
    size = 400
    nodes = np.arange(size)
    chain = sparse.csr_array(
        (
            np.ones(3 * size - 2),
            (
                np.concatenate([nodes, nodes[:-1], nodes[1:]]),
                np.concatenate([nodes, nodes[1:], nodes[:-1]]),
            ),
        ),
        shape=(size, size),
    )
    pairs = np.random.default_rng(0).integers(0, size, (6 * size, 2))
    random = sparse.csr_array(
        (
            np.ones(2 * len(pairs) + size),
            (
                np.concatenate([pairs[:, 0], pairs[:, 1], nodes]),
                np.concatenate([pairs[:, 1], pairs[:, 0], nodes]),
            ),
        ),
        shape=(size, size),
    )
    shuffled = np.random.default_rng(1).permutation(size)
    assert LinearSolver.envelope_fraction(chain[shuffled][:, shuffled]) < 0.01
    assert LinearSolver.envelope_fraction(random) > DENSE_ENVELOPE_FRACTION
    assert LinearSolver.envelope_fraction(sparse.csr_array(np.eye(1))) == 0.0
