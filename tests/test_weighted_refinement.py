from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import TriangulationSolver, ViewRays, WeightedRefinement


@pytest.mark.parametrize(
    ("create", "message"),
    [
        (lambda: WeightedRefinement(max_iterations=-1), "max iterations"),
        (lambda: WeightedRefinement(sample_count=0), "sample count"),
        (lambda: WeightedRefinement(step=0.0), "step"),
        (lambda: WeightedRefinement(initial_damping=np.inf), "damping"),
    ],
)
def test_refinement_rejects_invalid_settings(
    create: Callable[[], WeightedRefinement], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = create()


def test_refinement_validates_weights_and_counts() -> None:
    centers = np.random.default_rng(0).normal(size=(4, 3))
    rows = ViewRays(centers, np.array([0.0, 0.0, 10.0]) - centers).rows
    solver = TriangulationSolver()
    refinement = WeightedRefinement()
    with pytest.raises(ValueError, match="shape"):
        _ = refinement.solve(solver, rows, np.ones(3))
    with pytest.raises(ValueError, match="non-negative"):
        _ = refinement.solve(solver, rows, -np.ones(4))
    assert refinement.solve(solver, rows, np.array([1.0, 0.0, 0.0, 0.0])) is None
    without_iterations = WeightedRefinement(max_iterations=0).solve(
        solver, rows, np.ones(4)
    )
    assert without_iterations is not None
    np.testing.assert_allclose(without_iterations, [0.0, 0.0, 10.0], atol=1e-9)
