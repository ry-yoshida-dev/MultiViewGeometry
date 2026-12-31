from typing import cast

import numpy as np
import pytest
from array_type import Float64Array
from sample_consensus import MsacEvaluatorParameters, SACRunner

from multi_view_geometry import (
    RayTriangulator,
    TriangulationAngles,
    TriangulationMethod,
    TriangulationResidualCalculator,
    TriangulationSolver,
    ViewRays,
)
from multi_view_geometry.triangulation import RayGroups, RayPairTriangulator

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
        evaluator=MsacEvaluatorParameters(threshold=3 * SIGMA),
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


def angular_errors(
    points: Float64Array, centers: Float64Array, directions: Float64Array
) -> Float64Array:
    offsets = unit(points - centers)
    chords = np.linalg.norm(offsets - directions, axis=-1)
    angles: Float64Array = 2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))
    return angles


def far_and_near_pairs(
    count: int, seed: int
) -> tuple[Float64Array, Float64Array, Float64Array]:
    # Two cameras whose distances to the point differ by a factor of forty.
    generator = np.random.default_rng(seed)
    points = generator.uniform([-0.2, -0.2, 0.8], [0.2, 0.2, 1.2], (count, 3))
    centers = np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 38.0]])
    directions = add_noise(unit(points[:, np.newaxis] - centers), SIGMA, generator)
    return points, np.broadcast_to(centers, (count, 2, 3)), directions


@pytest.mark.parametrize("method", list(TriangulationMethod))
def test_each_method_intersects_exact_rays(method: TriangulationMethod) -> None:
    centers = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    rows = ViewRays(centers, POINT - centers).rows[np.newaxis]
    np.testing.assert_allclose(
        TriangulationSolver(method=method).solve_minimal(rows), [POINT], atol=1e-12
    )
    many = np.random.default_rng(4).normal(scale=3.0, size=(9, 3))
    result = RayTriangulator(method=method).triangulate(
        ViewRays(many, POINT - many), np.zeros(9, dtype=np.int64)
    )
    np.testing.assert_allclose(result.points, [POINT], atol=1e-10)


def test_two_ray_methods_rank_by_angular_cost() -> None:
    _, centers, directions = far_and_near_pairs(2000, 5)
    costs: dict[TriangulationMethod, float] = {}
    for method in TriangulationMethod:
        estimates, is_valid = RayPairTriangulator.points(
            centers[:, 0], directions[:, 0], centers[:, 1], directions[:, 1], method
        )
        errors = angular_errors(estimates[:, np.newaxis], centers, directions)
        # Noise can put a pair's closest points behind a camera; such pairs are
        # flagged and excluded alike by every method.
        assert np.mean(is_valid) > 0.99
        if method is TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT:
            # Weighting by inverse depth gives both rays the same angular error.
            np.testing.assert_allclose(
                errors[is_valid, 0], errors[is_valid, 1], rtol=1e-9, atol=1e-15
            )
        costs[method] = float(np.sum(errors[is_valid] ** 2))
    optimal = costs[TriangulationMethod.OPTIMAL_ANGULAR]
    assert optimal <= costs[TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT]
    assert optimal < 1e-2 * costs[TriangulationMethod.MIDPOINT]


def test_iterative_methods_reduce_the_angular_cost() -> None:
    generator = np.random.default_rng(6)
    count = 300
    points = generator.uniform([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0], (count, 3))
    centers = np.concatenate(
        [generator.normal(scale=0.3, size=(3, 3)), [[5.0, 0.0, 60.0]]]
    )
    directions = add_noise(unit(points[:, np.newaxis] - centers), SIGMA, generator)
    indices = np.repeat(np.arange(count), len(centers))
    rays = ViewRays(np.tile(centers, (count, 1)), directions.reshape(-1, 3))
    totals = {}
    for method in TriangulationMethod:
        result = RayTriangulator(method=method).triangulate(rays, indices)
        assert np.all(result.is_valid)
        residuals = angular_errors(result.points[:, np.newaxis], centers, directions)
        totals[method] = float(np.sum(residuals**2))
    assert (
        totals[TriangulationMethod.OPTIMAL_ANGULAR]
        <= totals[TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT]
        < totals[TriangulationMethod.MIDPOINT]
    )


def test_ray_weights_scale_the_influence_of_each_ray() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    directions = unit(POINT - centers)
    directions[0, :] = unit(directions[0, :] + [0.01, 0.0, 0.0])
    rays = ViewRays(centers, directions)
    indices = np.zeros(3, dtype=np.int64)
    triangulator = RayTriangulator()
    equal = triangulator.triangulate(rays, indices).points[0, :]
    light = triangulator.triangulate(rays, indices, weights=[1e-6, 1.0, 1.0]).points[
        0, :
    ]
    assert np.linalg.norm(light - POINT) < 0.01 * np.linalg.norm(equal - POINT)
    with pytest.raises(ValueError, match="shape"):
        _ = triangulator.triangulate(rays, indices, weights=[1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        _ = triangulator.triangulate(rays, indices, weights=[1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="iterations"):
        _ = RayTriangulator(iterations=-1)


def test_ray_groups_sum_and_find_the_widest_pair() -> None:
    generator = np.random.default_rng(7)
    sizes = np.array([0, 1, 2, 3, 5, 70, 129, 4])
    indices = generator.permutation(np.repeat(np.arange(len(sizes)), sizes))
    directions = unit(generator.normal(size=(len(indices), 3)) + [0.0, 0.0, 3.0])
    groups = RayGroups.from_indices(indices, len(sizes))
    np.testing.assert_array_equal(groups.counts, sizes)
    np.testing.assert_array_equal(groups.group_indices, indices)
    sums = groups.sums(directions)
    angles = groups.largest_angles(directions)
    for group, size in enumerate(cast(list[int], sizes.tolist())):
        members = directions[indices == group]
        np.testing.assert_allclose(
            sums[group, :], np.sum(members, axis=0, keepdims=True)[0, :], atol=1e-12
        )
        if size < 2:
            assert float(angles[group : group + 1].sum()) == 0.0
            continue
        cosines = np.clip(members @ members.T, -1.0, 1.0)
        widest = np.arccos(np.min(cosines.reshape(1, -1), axis=1, keepdims=True))
        np.testing.assert_allclose(angles[group : group + 1], widest[:, 0], atol=1e-7)


def test_triangulation_angles_of_known_points_match_the_triangulator() -> None:
    generator = np.random.default_rng(11)
    points = generator.uniform([-5.0, -5.0, 10.0], [5.0, 5.0, 30.0], (40, 3))
    sizes = generator.integers(1, 6, 40)
    indices = np.repeat(np.arange(40), sizes)
    centers = generator.normal(scale=2.0, size=(len(indices), 3))
    offsets = points[indices] - centers
    triangulated = RayTriangulator().triangulate(ViewRays(centers, offsets), indices)
    angles = TriangulationAngles.largest(3.0 * offsets, indices)
    np.testing.assert_allclose(angles, triangulated.triangulation_angles, atol=1e-12)
    is_single = np.equal(sizes, 1)
    np.testing.assert_array_equal(np.equal(angles, 0.0), is_single)
    padded = TriangulationAngles.largest(offsets, indices, point_count=45)
    np.testing.assert_array_equal(padded[40:], 0.0)
    np.testing.assert_allclose(padded[:40], angles)


def test_triangulation_angles_validate_their_input() -> None:
    directions = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    with pytest.raises(ValueError, match="directions"):
        _ = TriangulationAngles.largest(np.zeros((2, 3)), [0, 0])
    with pytest.raises(ValueError, match="shape"):
        _ = TriangulationAngles.largest(directions, [0])
    with pytest.raises(ValueError, match="integers"):
        _ = TriangulationAngles.largest(directions, [0.0, 0.0])
    with pytest.raises(ValueError, match="lie in"):
        _ = TriangulationAngles.largest(directions, [0, 1], point_count=1)
    angle = TriangulationAngles.largest(directions, [0, 0])
    np.testing.assert_allclose(angle, [np.arctan(0.1)])


@pytest.mark.parametrize("method", list(TriangulationMethod))
def test_consensus_with_each_method(method: TriangulationMethod) -> None:
    generator = np.random.default_rng(8)
    centers = generator.normal(scale=3.0, size=(30, 3))
    directions = add_noise(unit(POINT - centers), SIGMA, generator)
    is_outlier = np.arange(30) < 12
    directions[is_outlier] = unit(generator.normal(size=(12, 3)))
    result = SACRunner(
        solver=TriangulationSolver(method=method),
        residual_calculator=TriangulationResidualCalculator(),
        evaluator=MsacEvaluatorParameters(threshold=3 * SIGMA),
        seed=0,
    ).run(ViewRays(centers, directions))
    assert np.linalg.norm(result.model - POINT) < 0.2
    np.testing.assert_array_equal(result.is_inlier, np.logical_not(is_outlier))


@pytest.mark.parametrize("method", list(TriangulationMethod))
def test_triangulation_keeps_its_precision_far_from_the_origin(
    method: TriangulationMethod,
) -> None:
    # Earth-centred cameras two centimetres apart that see points eight metres away.
    generator = np.random.default_rng(31)
    origin = np.array([-3.9e6, 3.3e6, 3.7e6])
    points = origin + generator.normal(size=(50, 3)) + np.array([0.0, 0.0, 8.0])
    indices = np.repeat(np.arange(50), 4)
    centers = origin + 0.02 * generator.normal(size=(200, 3))
    rays = ViewRays(centers, unit(points[indices] - centers))
    result = RayTriangulator(method=method).triangulate(rays, indices)
    assert np.all(result.is_valid)
    # The coordinates themselves are rounded to 5e-10.
    np.testing.assert_allclose(result.points, points, rtol=0.0, atol=2e-6)


@pytest.mark.parametrize("method", list(TriangulationMethod))
@pytest.mark.parametrize("coordinate", [0.0, 5.0])
def test_rays_from_one_center_give_no_valid_point(
    method: TriangulationMethod, coordinate: float
) -> None:
    # The rays meet only at the center itself, in front of neither.
    centers = np.full((2, 3), coordinate)
    rays = ViewRays(centers, unit(np.array([[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]])))
    assert not RayTriangulator(method=method).triangulate(rays, [0, 0]).is_valid[0]
    points, is_determined = RayTriangulator(method=method).intersect(
        rays.centers, rays.directions, np.ones(2), RayGroups.single(2)
    )
    is_finite = np.all(np.isfinite(points), axis=-1)
    np.testing.assert_array_equal(is_finite, is_determined)
