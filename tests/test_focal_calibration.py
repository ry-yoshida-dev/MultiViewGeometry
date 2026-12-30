import numpy as np
import pytest
from array_type import Float64Array, IntegerArray

from multi_view_geometry import (
    EpipolarMatrixFitter,
    FetzerResidualCalculator,
    FocalCalibrator,
)
from multi_view_geometry.linear_algebra import LinearAlgebra

from .multi_view_scenes import random_rotations


def _calibrations(focals: Float64Array, principal_points: Float64Array) -> Float64Array:
    matrices = np.tile(np.eye(3), (len(focals), 1, 1))
    matrices[:, 0, 0] = focals
    matrices[:, 1, 1] = focals
    matrices[:, :2, 2] = principal_points
    return matrices


def _inverses(matrices: Float64Array) -> Float64Array:
    return np.asarray(np.linalg.inv(matrices), dtype=np.float64)


def _applied(matrix: Float64Array, points: Float64Array) -> Float64Array:
    # Points (N, 3) mapped by one matrix given as (1, 3, 3).
    return (points @ np.swapaxes(matrix, 1, 2)).reshape(-1, 3)


def _fundamentals(
    rotations: Float64Array,
    translations: Float64Array,
    first_calibrations: Float64Array,
    second_calibrations: Float64Array,
) -> Float64Array:
    # F = K_j^-T [t]x R K_i^-1 for each pair, with x_j = R x_i + t.
    essentials = LinearAlgebra.cross_matrices(translations) @ rotations
    return (
        np.swapaxes(_inverses(second_calibrations), 1, 2)
        @ essentials
        @ _inverses(first_calibrations)
    )


def _fixating(centers: Float64Array) -> Float64Array:
    # Rotations of cameras that all look at the origin, the z axis up.
    forward = -centers / np.linalg.norm(centers, axis=1, keepdims=True)
    right = LinearAlgebra.cross(forward, np.array([[0.0, 0.0, 1.0]]))
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = LinearAlgebra.cross(forward, right)
    return np.stack([right, down, forward], axis=1)


def _ring(
    count: int,
    generator: np.random.Generator,
    is_shared: bool = False,
    is_fixating: bool = False,
) -> tuple[Float64Array, IntegerArray, Float64Array, Float64Array]:
    # Cameras around a ring, each paired with its next three.
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    centers = np.stack(
        [10.0 * np.cos(angles), 10.0 * np.sin(angles), np.zeros(count)], axis=1
    )
    rotations = (
        _fixating(centers) if is_fixating else random_rotations(count, generator)
    )
    firsts = np.repeat(np.arange(count), 3)
    seconds = (firsts + np.tile(np.arange(1, 4), count)) % count
    pairs = np.stack([firsts, seconds], axis=1)
    focals = np.full(count, 700.0)
    principal_points = generator.uniform(300.0, 340.0, (count, 2))
    if is_shared:
        principal_points[:] = principal_points[:1]
    calibrations = _calibrations(focals, principal_points)
    relatives = rotations[seconds] @ np.swapaxes(rotations[firsts], 1, 2)
    translations = (
        rotations[seconds] @ (centers[firsts] - centers[seconds])[:, :, np.newaxis]
    )[:, :, 0]
    fundamentals = _fundamentals(
        relatives, translations, calibrations[firsts], calibrations[seconds]
    )
    return (fundamentals, pairs, principal_points, focals)


def test_residuals_vanish_at_the_true_focal_lengths() -> None:
    fundamentals, pairs, principal_points, focals = _ring(12, np.random.default_rng(0))
    coefficients = FetzerResidualCalculator.coefficients(
        fundamentals, principal_points[pairs[:, 0]], principal_points[pairs[:, 1]]
    )
    residuals = FetzerResidualCalculator.residuals(
        coefficients, focals[pairs[:, 0]], focals[pairs[:, 1]]
    )
    np.testing.assert_allclose(residuals, 0.0, atol=1e-9)
    shifted = FetzerResidualCalculator.residuals(
        coefficients, 1.2 * focals[pairs[:, 0]], 1.2 * focals[pairs[:, 1]]
    )
    assert np.all(np.abs(shifted) > 0.1)


@pytest.mark.parametrize("start", [805.0, 840.0])
def test_wrong_focal_lengths_are_corrected(start: float) -> None:
    fundamentals, pairs, principal_points, focals = _ring(20, np.random.default_rng(1))
    is_fixed = np.zeros(20, dtype=np.bool_)
    is_fixed[0] = True
    starts = np.full(20, start)
    starts[0] = 700.0
    result = FocalCalibrator().calibrate(
        fundamentals, pairs, principal_points, starts, is_fixed
    )
    assert not result.is_refined[0]
    assert result.focals[0] == 700.0
    np.testing.assert_allclose(result.focals, focals, rtol=1e-3)
    assert np.all(result.is_pair_consistent)
    assert np.all(np.isnan(result.uncertainties[:1]))
    assert np.all(result.uncertainties[1:] < 1e-3)


def test_focal_lengths_that_the_pairs_leave_undetermined_are_kept() -> None:
    # Cameras whose optical axes meet in one point: any focal length fits.
    fundamentals, pairs, principal_points, _ = _ring(
        12, np.random.default_rng(6), is_shared=True, is_fixating=True
    )
    starts = np.full(12, 840.0)
    result = FocalCalibrator().calibrate(
        fundamentals, pairs, principal_points, starts, np.zeros(12, dtype=np.bool_)
    )
    assert not np.any(result.is_refined)
    np.testing.assert_array_equal(result.focals, starts)
    assert np.all(result.uncertainties > 0.01)


def test_one_camera_shared_by_every_image_is_calibrated() -> None:
    # The pairs of one physical camera: one unknown, paired with itself.
    fundamentals, pairs, principal_points, _ = _ring(
        12, np.random.default_rng(5), is_shared=True
    )
    shared = np.zeros_like(pairs)
    result = FocalCalibrator().calibrate(
        fundamentals,
        shared,
        principal_points[:1],
        np.array([840.0]),
        np.zeros(1, dtype=np.bool_),
    )
    np.testing.assert_allclose(result.focals, [700.0], rtol=1e-3)
    assert np.all(result.is_pair_consistent)


def test_refinements_beyond_the_ratio_are_discarded() -> None:
    fundamentals, pairs, principal_points, _ = _ring(10, np.random.default_rng(2))
    starts = np.full(10, 700.0)
    starts[3] = 300.0
    result = FocalCalibrator(max_change_ratio=2.0).calibrate(
        fundamentals, pairs, principal_points, starts, np.zeros(10, dtype=np.bool_)
    )
    assert not result.is_refined[3]
    np.testing.assert_array_equal(result.focals[3:4], [300.0])
    unbounded = FocalCalibrator().calibrate(
        fundamentals, pairs, principal_points, starts, np.zeros(10, dtype=np.bool_)
    )
    assert unbounded.is_refined[3]
    np.testing.assert_allclose(unbounded.focals[3:4], [700.0], rtol=1e-3)
    assert np.sum(result.is_refined) == 9


@pytest.mark.parametrize(
    "start", [100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 1400.0, 2100.0, 3500.0]
)
def test_a_start_far_from_the_focal_length_reaches_it(start: float) -> None:
    # The Cauchy loss is flat far from the minimum, where a loose function
    # tolerance stops the solver early at a point that depends on rounding.
    fundamentals, pairs, principal_points, _ = _ring(10, np.random.default_rng(2))
    starts = np.full(10, 700.0)
    starts[3] = start
    result = FocalCalibrator().calibrate(
        fundamentals, pairs, principal_points, starts, np.zeros(10, dtype=np.bool_)
    )
    assert result.is_converged
    assert np.all(result.is_refined)
    np.testing.assert_allclose(result.focals, 700.0, rtol=1e-6)


def test_an_inconsistent_pair_is_flagged() -> None:
    fundamentals, pairs, principal_points, focals = _ring(12, np.random.default_rng(3))
    fundamentals[5] = np.random.default_rng(9).normal(size=(3, 3)) * float(
        np.linalg.norm(fundamentals[5:6])
    )
    result = FocalCalibrator().calibrate(
        fundamentals, pairs, principal_points, focals, np.zeros(12, dtype=np.bool_)
    )
    np.testing.assert_allclose(result.focals, focals, rtol=1e-2)
    assert not result.is_pair_consistent[5]
    assert np.sum(~result.is_pair_consistent) <= 2


def test_the_epipolar_matrix_fitter_recovers_the_fundamental_matrix_from_wrong_rays() -> (
    None
):
    generator = np.random.default_rng(4)
    rotations = random_rotations(1, generator)
    center = np.array([[1.0, 0.2, -0.1]])
    points = generator.uniform(-2.0, 2.0, (60, 3)) + np.array([[0.0, 0.0, 8.0]])
    principal_points = np.array([[320.0, 240.0], [300.0, 250.0]])
    truth = _calibrations(np.array([700.0, 650.0]), principal_points)
    assumed = _calibrations(np.array([840.0, 800.0]), principal_points)
    first_pixels = _applied(truth[:1], points)
    second_pixels = _applied(truth[1:] @ rotations, points - center)
    first_rays = _applied(_inverses(assumed[:1]), first_pixels)
    second_rays = _applied(_inverses(assumed[1:]), second_pixels)
    first_rays /= np.linalg.norm(first_rays, axis=1, keepdims=True)
    second_rays /= np.linalg.norm(second_rays, axis=1, keepdims=True)
    matrix = EpipolarMatrixFitter.fit(first_rays, second_rays)
    # Map M through the assumed calibrations: K_j^-T M K_i^-1.
    fundamental = (
        np.swapaxes(_inverses(assumed[1:]), 1, 2)
        @ matrix[np.newaxis]
        @ _inverses(assumed[:1])
    )
    expected = _fundamentals(
        rotations, _applied(rotations, -center), truth[:1], truth[1:]
    )
    sign = 1.0 if float(np.sum(fundamental * expected)) > 0.0 else -1.0
    fundamental *= sign / float(np.linalg.norm(fundamental))
    expected /= float(np.linalg.norm(expected))
    np.testing.assert_allclose(fundamental, expected, atol=1e-8)
    eight = EpipolarMatrixFitter.fit(first_rays[:8], second_rays[:8])
    np.testing.assert_allclose(np.abs(eight), np.abs(matrix), atol=1e-6)
    with pytest.raises(ValueError, match="8"):
        _ = EpipolarMatrixFitter.fit(first_rays[:7], second_rays[:7])


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_change_ratio"):
        _ = FocalCalibrator(max_change_ratio=1.0)
    with pytest.raises(ValueError, match="focals"):
        _ = FocalCalibrator().calibrate(
            np.zeros((0, 3, 3)),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros((1, 2)),
            np.array([-1.0]),
            np.zeros(1, dtype=np.bool_),
        )


def test_an_undetermined_camera_does_not_discard_the_others() -> None:
    # A camera that joins the graph through one pair whose fundamental matrix no
    # focal length fits: its residuals lie on the flat tail of the Cauchy loss.
    fundamentals, pairs, principal_points, focals = _ring(20, np.random.default_rng(1))
    generator = np.random.default_rng(3)
    scales = np.array([[1e-6, 1e-6, 1e-3], [1e-6, 1e-6, 1e-3], [1e-3, 1e-3, 1.0]])
    draws = np.asarray(generator.normal(size=(3, 3, 3)), dtype=np.float64)
    wrong = draws[2:] * scales
    result = FocalCalibrator().calibrate(
        np.concatenate([fundamentals, wrong]),
        np.concatenate([pairs, [[0, 20]]]),
        np.concatenate([principal_points, [[320.0, 240.0]]]),
        np.full(21, 840.0),
        np.zeros(21, dtype=np.bool_),
    )
    assert np.all(np.isinf(result.uncertainties[20:]))
    assert not result.is_refined[20]
    assert result.focals[20] == 840.0
    assert np.all(result.is_refined[:20])
    np.testing.assert_allclose(result.focals[:20], focals, rtol=1e-3)
