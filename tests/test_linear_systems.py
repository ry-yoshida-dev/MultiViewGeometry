import numpy as np
import pytest
import scipy.sparse as sparse

from multi_view_geometry import (
    AutomaticLinearSystemSolver,
    ConjugateGradientLinearSystemSolver,
    DenseCholeskyLinearSystemSolver,
    LinearSystemMethod,
    SparseLULinearSystemSolver,
)
from multi_view_geometry.linear_algebra import LinearAlgebra


def _grounded_chain(size: int) -> sparse.csr_array:
    # A chain Laplacian with its first node grounded: tridiagonal and positive definite.
    diagonal = np.full(size, 2.0)
    diagonal[-1] = 1.0
    nodes = np.arange(size)
    rows = np.concatenate([nodes, nodes[:-1], nodes[1:]])
    columns = np.concatenate([nodes, nodes[1:], nodes[:-1]])
    values = np.concatenate([diagonal, -np.ones(2 * (size - 1))])
    return sparse.csr_array((values, (rows, columns)), shape=(size, size))


def _random_graph(size: int, degree: int, seed: int) -> sparse.csr_array:
    # A regularized Laplacian of a random graph: its sparse factors fill in.
    pairs = np.random.default_rng(seed).integers(0, size, (degree * size // 2, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    adjacency = sparse.csr_array(
        (np.ones(2 * len(pairs)), (pairs.ravel(), pairs[:, ::-1].ravel())),
        shape=(size, size),
    )
    degrees = np.asarray(adjacency.sum(axis=1), dtype=np.float64)
    return sparse.csr_array(sparse.diags_array(degrees + 1e-3) - adjacency)


@pytest.mark.parametrize("size", [60, 1200])
@pytest.mark.parametrize("method", list(LinearSystemMethod))
def test_every_method_solves_a_grounded_chain(
    size: int, method: LinearSystemMethod
) -> None:
    matrix = _grounded_chain(size)
    right_hand_sides = np.random.default_rng(0).normal(size=(size, 2))
    for solver in (method.build(), method.build().prepared(matrix, 1)):
        solution = solver.solve(matrix, right_hand_sides)
        products = np.asarray(matrix @ solution.values, dtype=np.float64)
        np.testing.assert_allclose(products, right_hand_sides, atol=1e-6)
        assert solution.is_converged


@pytest.mark.parametrize("method", list(LinearSystemMethod))
def test_factorized_solves_match_single_solves(method: LinearSystemMethod) -> None:
    matrix = _random_graph(300, 6, 2)
    solver = method.build().prepared(matrix, 1)
    solve = solver.factorized(matrix)
    generator = np.random.default_rng(1)
    for _ in range(2):
        right_hand_sides = generator.normal(size=(300, 3))
        np.testing.assert_allclose(
            solve(right_hand_sides).values,
            solver.solve(matrix, right_hand_sides).values,
            rtol=1e-6,
            atol=1e-8,
        )


def test_factorized_semidefinite_systems_get_least_squares_solutions() -> None:
    laplacian = _grounded_chain(5)
    singular = sparse.csr_array(laplacian - sparse.diags_array([1.0, 0, 0, 0, 0]))
    right_hand_sides = np.array([[1.0], [-1.0], [0.0], [2.0], [-2.0]])
    solution = DenseCholeskyLinearSystemSolver().factorized(singular)(right_hand_sides)
    np.testing.assert_allclose(singular @ solution.values, right_hand_sides, atol=1e-10)
    assert solution.is_singular
    assert (
        not DenseCholeskyLinearSystemSolver()
        .factorized(laplacian)(right_hand_sides)
        .is_singular
    )


def test_prepared_sparse_ordering_is_reused_for_new_values() -> None:
    first = _random_graph(300, 6, 0)
    prepared = SparseLULinearSystemSolver().prepared(first, 1)
    assert isinstance(prepared, SparseLULinearSystemSolver)
    assert prepared.ordering is not None
    second = sparse.csr_array(first * 2.0 + sparse.eye_array(300))
    right_hand_sides = np.random.default_rng(1).normal(size=(300, 3))
    solution = prepared.solve(second, right_hand_sides).values
    np.testing.assert_allclose(second @ solution, right_hand_sides, atol=1e-9)


def test_block_jacobi_preconditioner_inverts_the_diagonal_blocks() -> None:
    matrix = sparse.csr_array(sparse.kron(_grounded_chain(5), np.diag([1.0, 2.0, 3.0])))
    solver = ConjugateGradientLinearSystemSolver(block_size=3)
    product = np.asarray(
        solver.preconditioner(matrix) @ matrix.toarray(), dtype=np.float64
    ).reshape(5, 3, 5, 3)
    diagonal_blocks = LinearAlgebra.einsum("aiaj->aij", product)
    np.testing.assert_allclose(
        diagonal_blocks, np.tile(np.eye(3), (5, 1, 1)), atol=1e-12
    )


def test_conjugate_gradient_reports_non_convergence() -> None:
    solver = ConjugateGradientLinearSystemSolver(
        tolerance=1e-14, max_iteration_factor=1
    )
    stuck = solver.solve(_grounded_chain(3000), np.ones((3000, 1)))
    assert not stuck.is_converged
    assert stuck.iterations == 3000


def test_inexact_solves_stop_at_the_forcing_tolerance() -> None:
    matrix = _random_graph(500, 8, 3)
    right_hand_sides = np.random.default_rng(4).normal(size=(500, 1))
    solver = ConjugateGradientLinearSystemSolver(forcing_tolerance=0.1)
    exact = solver.solve(matrix, right_hand_sides)
    inexact = solver.solve(matrix, right_hand_sides, is_inexact=True)
    assert inexact.is_converged
    assert inexact.iterations < exact.iterations
    residual = np.linalg.norm(matrix @ inexact.values - right_hand_sides)
    assert residual <= 0.1 * np.linalg.norm(right_hand_sides)


def test_a_semidefinite_matrix_gets_a_least_squares_solution() -> None:
    matrix = sparse.csr_array(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    solution = DenseCholeskyLinearSystemSolver().solve(
        matrix, np.array([[1.0], [-1.0]])
    )
    np.testing.assert_allclose(solution.values, [[0.5], [-0.5]])
    assert solution.is_singular


def test_automatic_choice_follows_the_envelope() -> None:
    solver = AutomaticLinearSystemSolver(always_dense_size=100)
    chain = _grounded_chain(400)
    shuffled = np.random.default_rng(1).permutation(400)
    shuffled_chain = sparse.csr_array(chain[shuffled][:, shuffled])
    random = _random_graph(400, 12, 0)
    assert solver.envelope_fraction(shuffled_chain) < 0.01
    assert solver.envelope_fraction(random) > solver.dense_envelope_fraction
    assert solver.envelope_fraction(sparse.csr_array(np.eye(1))) == 0.0
    assert isinstance(solver.chosen(shuffled_chain), SparseLULinearSystemSolver)
    assert isinstance(solver.chosen(random), DenseCholeskyLinearSystemSolver)
    assert isinstance(
        AutomaticLinearSystemSolver().chosen(random), DenseCholeskyLinearSystemSolver
    )


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        _ = ConjugateGradientLinearSystemSolver(tolerance=0.0)
    with pytest.raises(ValueError, match="block size"):
        _ = ConjugateGradientLinearSystemSolver(block_size=0)
    with pytest.raises(ValueError, match="dense sizes"):
        _ = AutomaticLinearSystemSolver(always_dense_size=10, dense_size_limit=5)
    with pytest.raises(ValueError, match="envelope"):
        _ = AutomaticLinearSystemSolver(dense_envelope_fraction=2.0)
