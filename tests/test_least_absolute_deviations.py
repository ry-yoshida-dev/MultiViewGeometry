import functools
import math
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.optimize import linprog

from multi_view_geometry import (
    AdmmL1Solver,
    AutomaticLinearSystemSolver,
    IrlsL1Solver,
    L1Problem,
    L1Solver,
    L1SolverMethod,
)


def _problem(seed: int) -> tuple[sparse.csr_array, np.ndarray]:
    # Differences of 40 grounded unknowns along a random graph, a third of whose
    # targets are gross outliers.
    generator = np.random.default_rng(seed)
    count = 40
    pairs = np.concatenate(
        [
            np.stack([np.arange(count), np.roll(np.arange(count), -1)], axis=1),
            generator.integers(0, count, (160, 2)),
        ]
    )
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    rows = np.repeat(np.arange(len(pairs)), 2)
    values = np.tile([-1.0, 1.0], len(pairs))
    full = sparse.csr_array((values, (rows, pairs.ravel())), shape=(len(pairs), count))
    matrix = sparse.csr_array(full[:, 1:])
    truth = generator.normal(size=(count, 2))
    truth[0] = 0.0
    targets = np.asarray(full @ truth) + generator.normal(0.0, 0.01, (len(pairs), 2))
    is_outlier = generator.random(len(pairs)) < 0.3
    targets[is_outlier] += generator.normal(0.0, 3.0, (int(is_outlier.sum()), 2))
    return (matrix, targets)


def _optimal_cost(matrix: sparse.csr_array, target: np.ndarray) -> float:
    # min Σ t subject to −t ≤ A x − b ≤ t, by linear programming.
    rows, columns = matrix.shape
    dense = matrix.toarray()
    identity = np.eye(rows)
    constraints = np.block([[dense, -identity], [-dense, -identity]])
    bounds = [(None, None)] * columns + [(0.0, None)] * rows
    result = linprog(
        np.concatenate([np.zeros(columns), np.ones(rows)]),
        A_ub=constraints,
        b_ub=np.concatenate([target, -target]),
        bounds=bounds,
        method="highs",
    )
    return cast(float, result.fun)


@pytest.mark.parametrize(
    ("solver", "tolerance"),
    [
        (AdmmL1Solver(1.0, 1.0, 1e-9, 1e-9, 5000, 5000), 1e-4),
        (IrlsL1Solver(smoothing=1e-9, tolerance=1e-10, max_iterations=500), 1e-6),
    ],
)
def test_solvers_reach_the_linear_programming_optimum(
    solver: L1Solver, tolerance: float
) -> None:
    matrix, targets = _problem(0)
    problem = L1Problem(matrix, AutomaticLinearSystemSolver())
    solution = solver.solve(problem, targets)
    costs = np.sum(np.abs(matrix @ solution.values - targets), axis=0)
    for column in range(len(targets.T)):
        optimum = _optimal_cost(matrix, targets[:, column])
        assert costs[column] <= optimum * (1.0 + tolerance)
    assert solution.iterations > 0


@pytest.mark.parametrize("method", list(L1SolverMethod))
def test_default_solvers_come_close_to_the_optimum(method: L1SolverMethod) -> None:
    matrix, targets = _problem(1)
    problem = L1Problem(matrix, AutomaticLinearSystemSolver())
    solution = method.build().solve(problem, targets, round_index=4)
    costs = np.sum(np.abs(matrix @ solution.values - targets), axis=0)
    optima = [_optimal_cost(matrix, targets[:, column]) for column in range(2)]
    np.testing.assert_allclose(costs, optima, rtol=2e-2)


def test_admm_doubles_its_iteration_limit_with_each_round() -> None:
    solver = AdmmL1Solver()
    assert [solver.iteration_limit(index) for index in range(6)] == [
        10,
        20,
        40,
        80,
        100,
        100,
    ]


def test_iteration_limits_are_reported() -> None:
    matrix, targets = _problem(2)
    problem = L1Problem(matrix, AutomaticLinearSystemSolver())
    solution = AdmmL1Solver(1.0, 1.0, 0.0, 0.0, 3, 3).solve(problem, targets)
    assert solution.iterations == 3
    assert not solution.is_converged
    empty = L1Problem(sparse.csr_array((0, 0)), AutomaticLinearSystemSolver())
    assert IrlsL1Solver().solve(empty, np.zeros((0, 3))).is_converged


@pytest.mark.parametrize(
    "solver",
    [
        AdmmL1Solver(is_warm_started=True),
        AdmmL1Solver(is_penalty_adapted=True, penalty=100.0),
        AdmmL1Solver(is_warm_started=True, is_penalty_adapted=True),
    ],
)
def test_admm_options_come_close_to_the_optimum(solver: AdmmL1Solver) -> None:
    matrix, targets = _problem(1)
    problem = L1Problem(matrix, AutomaticLinearSystemSolver())
    first = solver.solve(problem, targets, round_index=4)
    assert first.duals is not None
    assert first.duals.shape == targets.shape
    # A second round on the residuals of the first starts from its state.
    residuals = np.asarray(targets - matrix @ first.values, dtype=np.float64)
    second = solver.solve(problem, residuals, round_index=4, previous=first)
    values = first.values + second.values
    costs = np.sum(np.abs(matrix @ values - targets), axis=0)
    optima = [_optimal_cost(matrix, targets[:, column]) for column in range(2)]
    np.testing.assert_allclose(costs, optima, rtol=2e-2)


def test_residual_balancing_moves_a_poor_penalty() -> None:
    matrix, targets = _problem(1)
    problem = L1Problem(matrix, AutomaticLinearSystemSolver())
    solution = AdmmL1Solver(penalty=1e4, is_penalty_adapted=True).solve(
        problem, targets, round_index=4
    )
    assert solution.penalty is not None
    assert solution.penalty < 1e4


@pytest.mark.parametrize(
    "create",
    [
        functools.partial(AdmmL1Solver, penalty=0.0),
        functools.partial(AdmmL1Solver, relaxation=2.0),
        functools.partial(AdmmL1Solver, absolute_tolerance=-1.0),
        functools.partial(AdmmL1Solver, relative_tolerance=math.nan),
        functools.partial(AdmmL1Solver, initial_iterations=200),
        functools.partial(AdmmL1Solver, penalty_balance=1.0),
        functools.partial(AdmmL1Solver, penalty_factor=math.inf),
        functools.partial(IrlsL1Solver, smoothing=0.0),
        functools.partial(IrlsL1Solver, tolerance=math.inf),
        functools.partial(IrlsL1Solver, max_iterations=0),
    ],
)
def test_invalid_settings_are_rejected(create: Callable[[], L1Solver]) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = create()
