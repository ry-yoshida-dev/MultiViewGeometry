from collections.abc import Callable

import numpy as np
import pytest
from array_type import Float64Array

from multi_view_geometry import (
    DerivativeMethod,
    EightPointRelativePoseSolver,
    EpipolarDistance,
    FivePointRelativePoseSolver,
    HomographyDistance,
    HomographySolver,
    P3PSolver,
    PointRays,
    RayPairs,
    RefinableModel,
    TriangulationSolver,
    ViewRays,
    WeightedRefinement,
)
from multi_view_geometry.pose_parameters import PoseParameters

from .conftest import add_noise, random_rotation, two_view_scene, unit

SIGMA = 1.0 / 200.0
Problem = Callable[[], tuple[Float64Array, Float64Array]]
ANALYTIC = WeightedRefinement(derivative=DerivativeMethod.ANALYTIC)
NUMERIC = WeightedRefinement(derivative=DerivativeMethod.CENTRAL_DIFFERENCE)


def relative_problem() -> tuple[Float64Array, Float64Array]:
    scene = two_view_scene(0, count=40)
    generator = np.random.default_rng(1)
    rows = RayPairs(
        add_noise(scene.first_rays, SIGMA, generator),
        add_noise(scene.second_rays, SIGMA, generator),
    ).rows
    return PoseParameters.pack(scene.rotation, scene.unit_translation), rows


def absolute_problem() -> tuple[Float64Array, Float64Array]:
    generator = np.random.default_rng(2)
    rotation = random_rotation(generator)
    center = np.array([1.0, -2.0, 0.5])
    points = center + unit(generator.normal(size=(40, 3))) * generator.uniform(
        2.0, 20.0, (40, 1)
    )
    rays = add_noise(unit((points - center) @ rotation.T), SIGMA, generator)
    return PoseParameters.pack(rotation, -rotation @ center), PointRays(
        rays, points
    ).rows


def triangulation_problem() -> tuple[Float64Array, Float64Array]:
    generator = np.random.default_rng(3)
    point = np.array([1.0, 2.0, 15.0])
    centers = generator.normal(scale=3.0, size=(12, 3))
    directions = add_noise(unit(point - centers), SIGMA, generator)
    return point, ViewRays(centers, directions).rows


def homography_problem() -> tuple[Float64Array, Float64Array]:
    generator = np.random.default_rng(4)
    rotation = random_rotation(generator)
    translation = generator.normal(scale=0.3, size=3)
    normal = unit(np.array([0.2, -0.3, 1.0]))
    # Rays in every direction, toward the plane n . X = 1 or away from it.
    directions = unit(generator.normal(size=(40, 3)))
    points = directions / (directions @ normal)[:, np.newaxis]
    matrix = rotation + np.outer(translation, normal)
    rows = RayPairs(
        add_noise(unit(points), SIGMA, generator),
        add_noise(unit(points @ rotation.T + translation), SIGMA, generator),
    ).rows
    return (matrix / np.linalg.norm(matrix)).ravel(), rows


PROBLEMS = [
    (FivePointRelativePoseSolver(distance=EpipolarDistance.ANGULAR), relative_problem),
    (FivePointRelativePoseSolver(distance=EpipolarDistance.SAMPSON), relative_problem),
    (EightPointRelativePoseSolver(), relative_problem),
    (P3PSolver(), absolute_problem),
    (TriangulationSolver(), triangulation_problem),
    (HomographySolver(distance=HomographyDistance.SAMPSON), homography_problem),
    (HomographySolver(distance=HomographyDistance.TRANSFER), homography_problem),
]


@pytest.mark.parametrize(("model", "problem"), PROBLEMS)
def test_analytic_jacobians_match_central_differences(
    model: RefinableModel, problem: Problem
) -> None:
    parameters, rows = problem()
    analytic = ANALYTIC.linearization(model, parameters, rows)
    numeric = NUMERIC.linearization(model, parameters, rows)
    np.testing.assert_allclose(analytic.residuals, numeric.residuals, atol=1e-15)
    assert analytic.jacobians.shape == (
        len(rows),
        analytic.residuals.shape[1],
        model.degrees_of_freedom,
    )
    scale = float(np.linalg.norm(analytic.jacobians.ravel(), np.inf))
    np.testing.assert_allclose(
        analytic.jacobians, numeric.jacobians, rtol=0.0, atol=1e-7 * scale
    )


@pytest.mark.parametrize(("model", "problem"), PROBLEMS)
def test_both_derivatives_refine_to_the_same_solution(
    model: RefinableModel, problem: Problem
) -> None:
    parameters, rows = problem()
    weights = np.ones(len(rows))
    solutions = [
        refinement.solve(model, rows, weights, initial=parameters)
        for refinement in (ANALYTIC, NUMERIC)
    ]
    assert solutions[0] is not None
    assert solutions[1] is not None
    np.testing.assert_allclose(solutions[0], solutions[1], atol=1e-6)
