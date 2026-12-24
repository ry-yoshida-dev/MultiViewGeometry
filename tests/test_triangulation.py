import numpy as np
import pytest
from sample_consensus import MsacEvaluatorConfig, SACRunner

from multi_view_geometry import (
    RayTriangulator,
    TriangulationResidualCalculator,
    TriangulationSolver,
    ViewRays,
)

from .conftest import add_noise, unit

SIGMA = 1.0 / 500.0
POINT = np.array([3.0, -2.0, 20.0])


def test_minimal_solution_intersects_two_rays() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    rows = ViewRays(centers, POINT - centers).rows[np.newaxis]
    np.testing.assert_allclose(TriangulationSolver().solve_minimal(rows), [POINT])


def test_points_behind_or_parallel_rays_are_rejected() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    solver = TriangulationSolver()
    behind = ViewRays(centers, centers - POINT).rows[np.newaxis]
    assert solver.solve_minimal(behind).shape == (0, 3)
    parallel = ViewRays(centers, np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])).rows
    assert not solver.screen_samples(parallel[np.newaxis])[0]


def test_residual_is_the_ray_angle() -> None:
    centers = np.random.default_rng(0).normal(size=(5, 3))
    rows = ViewRays(centers, POINT - centers).rows
    calculator = TriangulationResidualCalculator()
    np.testing.assert_allclose(
        calculator.calculate(POINT[np.newaxis], rows), 0.0, atol=1e-7
    )
    behind = ViewRays(centers, centers - POINT).rows
    np.testing.assert_allclose(
        calculator.calculate(POINT[np.newaxis], behind), np.pi, atol=1e-7
    )


def test_consensus_rejects_wrong_rays() -> None:
    generator = np.random.default_rng(1)
    centers = generator.normal(scale=3.0, size=(12, 3))
    directions = add_noise(unit(POINT - centers), SIGMA, generator)
    directions[:4] = unit(generator.normal(size=(4, 3)))
    result = SACRunner(
        solver=TriangulationSolver(),
        residual_calculator=TriangulationResidualCalculator(),
        evaluator_config=MsacEvaluatorConfig(threshold=3 * SIGMA),
        seed=0,
    ).run(ViewRays(centers, directions))
    assert np.linalg.norm(result.model - POINT) < 0.2
    np.testing.assert_array_equal(result.is_inlier, np.arange(12) >= 4)


def test_weighted_solution_ignores_unweighted_rays() -> None:
    generator = np.random.default_rng(2)
    centers = generator.normal(scale=3.0, size=(6, 3))
    directions = unit(POINT - centers)
    directions[0] = [1.0, 0.0, 0.0]
    weights = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    point = TriangulationSolver().solve_weighted(
        ViewRays(centers, directions).rows, weights
    )
    assert point is not None
    np.testing.assert_allclose(point, POINT, atol=1e-9)


def test_ray_triangulator_handles_many_points() -> None:
    generator = np.random.default_rng(3)
    points = generator.uniform(-5.0, 5.0, (50, 3)) + [0.0, 0.0, 30.0]
    centers = generator.normal(scale=2.0, size=(8, 3))
    point_indices = np.repeat(np.arange(50), 8)
    camera_centers = np.tile(centers, (50, 1))
    rays = ViewRays(camera_centers, points[point_indices] - camera_centers)
    result = RayTriangulator().triangulate(rays, point_indices)
    np.testing.assert_allclose(result.points, points, atol=1e-9)
    assert np.all(result.is_valid)
    offsets = unit(points[:, np.newaxis] - centers)
    cosines = offsets @ np.swapaxes(offsets, -1, -2)
    np.testing.assert_allclose(
        result.triangulation_angles,
        np.arccos(np.clip(cosines.min(axis=(1, 2)), -1.0, 1.0)),
        atol=1e-7,
    )


def test_ray_triangulator_flags_undetermined_and_behind_points() -> None:
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    directions = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -10.0],
        ]
    )
    result = RayTriangulator().triangulate(
        ViewRays(centers, directions), np.array([0, 0, 1, 2, 2]), point_count=4
    )
    np.testing.assert_allclose(result.points[:1], [[0.0, 0.0, 10.0]], atol=1e-12)
    np.testing.assert_array_equal(result.is_valid, [True, False, False, False])
    np.testing.assert_array_equal(np.isnan(result.points[[1, 3]]), True)
    np.testing.assert_array_equal(result.triangulation_angles[[1, 3]], [0.0, 0.0])


def test_ray_triangulator_rejects_invalid_input() -> None:
    rays = ViewRays(np.zeros((2, 3)), np.ones((2, 3)))
    triangulator = RayTriangulator()
    with pytest.raises(ValueError, match="shape"):
        _ = triangulator.triangulate(rays, np.array([0]))
    with pytest.raises(ValueError, match="integers"):
        _ = triangulator.triangulate(rays, np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        _ = triangulator.triangulate(rays, np.array([0, 1]), point_count=1)
    with pytest.raises(ValueError, match="condition limit"):
        _ = RayTriangulator(condition_limit=1.0)
