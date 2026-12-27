from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import TriangulationSolver, ViewRays, WeightedModelRefiner


@pytest.mark.parametrize(
    ("create", "message"),
    [
        (lambda: WeightedModelRefiner(max_iterations=-1), "max iterations"),
        (lambda: WeightedModelRefiner(sample_count=0), "sample count"),
        (
            lambda: WeightedModelRefiner(warm_start_sample_count=-1),
            "warm start sample count",
        ),
        (lambda: WeightedModelRefiner(step=0.0), "step"),
        (lambda: WeightedModelRefiner(initial_damping=np.inf), "damping"),
    ],
)
def test_refinement_rejects_invalid_settings(
    create: Callable[[], WeightedModelRefiner], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = create()


def test_refinement_validates_weights_and_counts() -> None:
    centers = np.random.default_rng(0).normal(size=(4, 3))
    rows = ViewRays(centers, np.array([0.0, 0.0, 10.0]) - centers).rows
    solver = TriangulationSolver()
    refiner = WeightedModelRefiner()
    with pytest.raises(ValueError, match="shape"):
        _ = refiner.solve(solver, rows, np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        _ = refiner.solve(solver, rows, -np.ones(4))
    assert refiner.solve(solver, rows, np.array([1.0, 0.0, 0.0, 0.0])) is None
    without_iterations = WeightedModelRefiner(max_iterations=0).solve(
        solver, rows, np.ones(4)
    )
    assert without_iterations is not None
    np.testing.assert_allclose(without_iterations, [0.0, 0.0, 10.0], atol=1e-9)


def test_warm_start_refines_the_given_parameters() -> None:
    generator = np.random.default_rng(1)
    point = np.array([1.0, -1.0, 12.0])
    centers = generator.normal(scale=2.0, size=(10, 3))
    directions = point - centers
    directions += generator.normal(scale=0.01, size=directions.shape)
    rows = ViewRays(centers, directions).rows
    solver = TriangulationSolver()
    weights = np.ones(len(rows))
    cold = WeightedModelRefiner(warm_start_sample_count=0)
    initial = point + 0.5
    warm = cold.solve(solver, rows, weights, initial=initial)
    reference = WeightedModelRefiner(max_iterations=50).solve(solver, rows, weights)
    assert warm is not None
    assert reference is not None
    np.testing.assert_allclose(warm, reference, atol=1e-8)
    unchanged = WeightedModelRefiner(max_iterations=0, warm_start_sample_count=0).solve(
        solver, rows, weights, initial=initial
    )
    assert unchanged is not None
    np.testing.assert_array_equal(unchanged, initial)
