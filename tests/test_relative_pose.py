import numpy as np
import pytest
from array_type import Float64Array
from sample_consensus import MagsacEvaluatorConfig, MsacEvaluatorConfig, SACRunner

from multi_view_geometry import (
    EightPointRelativePoseSolver,
    EpipolarDistance,
    EpipolarResidualCalculator,
    EssentialMatrices,
    FivePointRelativePoseSolver,
    Pose,
    RayPairs,
    RelativePoseSolver,
)
from multi_view_geometry.pose_parameters import PoseParameters

from .conftest import (
    TwoViewScene,
    add_noise,
    replace_with_outliers,
    rotation_errors,
    two_view_scene,
    unit,
)

SIGMA = 1.0 / 500.0


def pose_errors(parameters: Float64Array, scene: TwoViewScene) -> Float64Array:
    angles = rotation_errors(PoseParameters.rotations(parameters), scene.rotation)
    translations = PoseParameters.translations(parameters)
    distances = np.linalg.norm(translations - scene.unit_translation, axis=-1)
    return angles + distances


def minimal_samples(scene: TwoViewScene, size: int, count: int) -> Float64Array:
    rows = RayPairs(scene.first_rays, scene.second_rays).rows
    generator = np.random.default_rng(0)
    return np.stack(
        [rows[generator.choice(len(rows), size, replace=False)] for _ in range(count)]
    )


@pytest.mark.parametrize(
    ("is_planar", "is_omnidirectional"), [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("seed", range(3))
def test_five_point_recovers_the_pose_from_each_sample(
    seed: int, is_planar: bool, is_omnidirectional: bool
) -> None:
    scene = two_view_scene(
        seed, is_planar=is_planar, is_omnidirectional=is_omnidirectional
    )
    solver = FivePointRelativePoseSolver()
    samples = minimal_samples(scene, 5, 10)
    for index in range(len(samples)):
        poses = solver.solve_minimal(samples[index : index + 1])
        assert np.min(pose_errors(poses, scene)) < 1e-5


@pytest.mark.parametrize(
    "solver", [FivePointRelativePoseSolver(), EightPointRelativePoseSolver()]
)
def test_pure_translation_is_solved(solver: RelativePoseSolver) -> None:
    generator = np.random.default_rng(4)
    points = generator.uniform([-5.0, -5.0, 5.0], [5.0, 5.0, 11.0], (60, 3))
    scene = TwoViewScene(np.eye(3), np.array([-1.0, 0.0, 0.0]), points)
    samples = minimal_samples(scene, solver.sample_size, 20)
    for index in range(len(samples)):
        poses = solver.solve_minimal(samples[index : index + 1])
        assert np.min(pose_errors(poses, scene)) < 1e-5


@pytest.mark.parametrize("is_omnidirectional", [False, True])
def test_eight_point_recovers_the_pose_from_each_sample(
    is_omnidirectional: bool,
) -> None:
    scene = two_view_scene(4, is_omnidirectional=is_omnidirectional)
    poses = EightPointRelativePoseSolver().solve_minimal(minimal_samples(scene, 8, 10))
    assert len(poses) == 10
    np.testing.assert_array_less(pose_errors(poses, scene), 1e-8)


def test_decompositions_contain_the_pose_in_front() -> None:
    scene = two_view_scene(5)
    matrix = EssentialMatrices.from_poses(scene.rotation, scene.unit_translation)
    rotations, translations = EssentialMatrices.decompositions(matrix)
    errors = pose_errors(PoseParameters.pack(rotations, translations), scene)
    assert np.count_nonzero(errors < 1e-10) == 1
    front = EssentialMatrices.in_front(
        rotations, translations, scene.first_rays, scene.second_rays
    )
    is_all_front = np.equal(np.sum(front, axis=-1), len(scene.points))
    np.testing.assert_array_equal(is_all_front, np.less(errors, 1e-10))


def test_residual_approximates_the_angle_off_the_epipolar_plane() -> None:
    scene = two_view_scene(6)
    truth = PoseParameters.pack(scene.rotation, scene.unit_translation)[np.newaxis]
    rows = RayPairs(scene.first_rays, scene.second_rays).rows
    calculator = EpipolarResidualCalculator()
    np.testing.assert_allclose(calculator.calculate(truth, rows), 0.0, atol=1e-12)
    matrix = EssentialMatrices.from_poses(scene.rotation, scene.unit_translation)
    normals = unit(scene.first_rays @ matrix.T)
    angle = 1e-4
    tilted = unit(scene.second_rays + angle * normals)
    residuals = calculator.calculate(truth, RayPairs(scene.first_rays, tilted).rows)
    # The angle is shared between the two rays, so the distance lies below it.
    assert np.all(residuals <= angle * 1.01)
    assert np.all(residuals >= angle * 0.3)


def test_retract_keeps_a_unit_translation() -> None:
    scene = two_view_scene(7)
    parameters = PoseParameters.pack(scene.rotation, scene.unit_translation)
    solver = FivePointRelativePoseSolver()
    moved = solver.retract(
        parameters, np.array([[0.0] * 5, [0.1, -0.2, 0.3, 0.4, -0.5]])
    )
    np.testing.assert_allclose(moved[:1], parameters[np.newaxis], atol=1e-15)
    np.testing.assert_allclose(
        np.linalg.norm(PoseParameters.translations(moved), axis=-1), 1.0
    )


@pytest.mark.parametrize(
    "solver", [FivePointRelativePoseSolver(), EightPointRelativePoseSolver()]
)
def test_weighted_solution_improves_on_the_noise(solver: RelativePoseSolver) -> None:
    scene = two_view_scene(8, count=200)
    generator = np.random.default_rng(1)
    rows = RayPairs(
        add_noise(scene.first_rays, SIGMA, generator),
        add_noise(scene.second_rays, SIGMA, generator),
    ).rows
    weights = np.ones(len(rows))
    weights[:20] = 0.0
    parameters = solver.solve_weighted(rows, weights)
    assert parameters is not None
    assert pose_errors(parameters[np.newaxis], scene)[0] < 0.02
    truth = PoseParameters.pack(scene.rotation, scene.unit_translation)
    costs = [
        float(np.sum(solver.refinement_residuals(model[np.newaxis], rows[20:]) ** 2))
        for model in (parameters, truth)
    ]
    assert costs[0] <= costs[1]
    assert solver.solve_weighted(rows, np.zeros(len(rows))) is None


@pytest.mark.parametrize(
    "solver", [FivePointRelativePoseSolver(), EightPointRelativePoseSolver()]
)
@pytest.mark.parametrize("is_omnidirectional", [False, True])
def test_consensus_rejects_outliers(
    solver: RelativePoseSolver, is_omnidirectional: bool
) -> None:
    scene = two_view_scene(9, count=300, is_omnidirectional=is_omnidirectional)
    generator = np.random.default_rng(2)
    second, is_outlier = replace_with_outliers(
        add_noise(scene.second_rays, SIGMA, generator), 0.4, generator
    )
    data = RayPairs(add_noise(scene.first_rays, SIGMA, generator), second)
    for config in (
        MsacEvaluatorConfig(threshold=3 * SIGMA),
        MagsacEvaluatorConfig(threshold=3 * SIGMA),
    ):
        result = SACRunner(
            solver=solver,
            residual_calculator=EpipolarResidualCalculator(),
            evaluator_config=config,
            seed=0,
        ).run(data)
        assert isinstance(result.model, Pose)
        # Outliers that happen to lie near their epipolar lines pass any threshold
        # and pull the estimate along its weakest direction.
        assert pose_errors(result.model.parameters[np.newaxis], scene)[0] < 0.05
        assert np.mean(result.is_inlier[np.logical_not(is_outlier)]) > 0.95
        assert np.mean(result.is_inlier[is_outlier]) < 0.05


def brute_force_angular_distances(
    rotation: Float64Array, translation: Float64Array, rows: Float64Array
) -> Float64Array:
    # The root of the least summed squared sines of the angles from the two rays to
    # a plane through the translation, over a dense pencil of planes, then refined.
    axis = unit(translation)
    first = unit(np.cross(axis, [1.0, 0.0, 0.0]))
    second = np.cross(axis, first)
    rotated = rows[:, :3] @ rotation.T
    observed = rows[:, 3:]

    def costs(angles: Float64Array) -> Float64Array:
        normals = (
            np.cos(angles)[..., np.newaxis] * first
            + np.sin(angles)[..., np.newaxis] * second
        )
        return (
            np.sum(normals * rotated[:, np.newaxis], axis=-1) ** 2
            + np.sum(normals * observed[:, np.newaxis], axis=-1) ** 2
        )

    angles = np.broadcast_to(np.linspace(0.0, np.pi, 4001), (len(rows), 4001))
    width = np.pi / 4000
    for _ in range(6):
        best = angles[np.arange(len(rows)), np.argmin(costs(angles), axis=-1)]
        angles = best[:, np.newaxis] + np.linspace(-width, width, 201)
        width /= 50.0
    return np.sqrt(np.min(costs(angles), axis=-1))


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 0.1, 0.5])
def test_angular_distance_is_the_exact_rotation_onto_an_epipolar_plane(
    scale: float,
) -> None:
    scene = two_view_scene(10, count=30, is_omnidirectional=True)
    generator = np.random.default_rng(3)
    rows = RayPairs(
        add_noise(scene.first_rays, scale, generator),
        add_noise(scene.second_rays, scale, generator),
    ).rows
    truth = PoseParameters.pack(scene.rotation, scene.unit_translation)[np.newaxis]
    calculated = EpipolarResidualCalculator().calculate(truth, rows)[0, :]
    expected = brute_force_angular_distances(
        scene.rotation, scene.unit_translation, rows
    )
    np.testing.assert_allclose(calculated, expected, rtol=1e-8, atol=1e-15)


def test_sampson_distance_agrees_to_first_order() -> None:
    scene = two_view_scene(11, count=50)
    truth = PoseParameters.pack(scene.rotation, scene.unit_translation)[np.newaxis]
    angular = EpipolarResidualCalculator(distance=EpipolarDistance.ANGULAR)
    sampson = EpipolarResidualCalculator(distance=EpipolarDistance.SAMPSON)
    generator = np.random.default_rng(4)
    gaps: list[float] = []
    for scale in (1e-5, 1e-3, 1e-1):
        rows = RayPairs(
            scene.first_rays, add_noise(scene.second_rays, scale, generator)
        ).rows
        exact = angular.calculate(truth, rows)
        approximate = sampson.calculate(truth, rows)
        np.testing.assert_array_equal(
            np.sign(angular.signed(truth, rows)), np.sign(sampson.signed(truth, rows))
        )
        gaps.append(float(np.max(np.abs(approximate - exact) / exact)))
    # The relative gap grows with the squared error.
    assert gaps[0] < 1e-8
    assert gaps[0] < gaps[1] < gaps[2]


def test_distances_of_rays_along_the_translation() -> None:
    translation = np.array([0.0, 0.0, 1.0])
    parameters = PoseParameters.pack(np.eye(3), translation)[np.newaxis]
    rows = RayPairs(
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    ).rows
    for distance in EpipolarDistance:
        calculated = EpipolarResidualCalculator(distance=distance).calculate(
            parameters, rows
        )
        np.testing.assert_array_equal(calculated, [[0.0, 0.0]])


def test_exact_decompositions_contain_both_rotations() -> None:
    scene = two_view_scene(12)
    matrix = EssentialMatrices.from_poses(scene.rotation, scene.unit_translation)
    rotations, translation = EssentialMatrices.exact_decompositions(
        3.0 * matrix[np.newaxis]
    )
    twisted = (
        2.0 * np.outer(scene.unit_translation, scene.unit_translation) - np.eye(3)
    ) @ scene.rotation
    first = translation[0, :]
    sign = 1.0 if float(first @ scene.unit_translation) > 0.0 else -1.0
    np.testing.assert_allclose(sign * first, scene.unit_translation)
    is_first = rotation_errors(rotations[0, 0, :, :], scene.rotation) < 1e-12
    expected = np.stack(
        [scene.rotation, twisted] if is_first else [twisted, scene.rotation]
    )
    np.testing.assert_allclose(rotations[0, ...], expected, atol=1e-12)


def test_front_poses_choose_the_pose_in_front_from_one_pair() -> None:
    scene = two_view_scene(13)
    matrix = EssentialMatrices.from_poses(scene.rotation, scene.unit_translation)
    count = len(scene.points)
    matrices = np.broadcast_to(matrix, (count, 3, 3))
    rotations, translations = EssentialMatrices.front_poses(
        matrices, scene.first_rays, scene.second_rays
    )
    np.testing.assert_allclose(
        rotations, np.broadcast_to(scene.rotation, (count, 3, 3)), atol=1e-12
    )
    np.testing.assert_allclose(
        translations, np.broadcast_to(scene.unit_translation, (count, 3)), atol=1e-12
    )


@pytest.mark.parametrize("distance", list(EpipolarDistance))
@pytest.mark.parametrize(
    "solver_type", [FivePointRelativePoseSolver, EightPointRelativePoseSolver]
)
def test_consensus_with_each_distance(
    solver_type: type[RelativePoseSolver], distance: EpipolarDistance
) -> None:
    scene = two_view_scene(14, count=300)
    generator = np.random.default_rng(5)
    second, is_outlier = replace_with_outliers(
        add_noise(scene.second_rays, SIGMA, generator), 0.4, generator
    )
    result = SACRunner(
        solver=solver_type(distance=distance),
        residual_calculator=EpipolarResidualCalculator(distance=distance),
        evaluator_config=MagsacEvaluatorConfig(threshold=3 * SIGMA),
        seed=0,
    ).run(RayPairs(add_noise(scene.first_rays, SIGMA, generator), second))
    assert pose_errors(result.model.parameters[np.newaxis], scene)[0] < 0.05
    assert np.mean(result.is_inlier[np.logical_not(is_outlier)]) > 0.95
    assert np.mean(result.is_inlier[is_outlier]) < 0.05
