import numpy as np
import pytest

from multi_view_geometry import RelativeDirections
from multi_view_geometry.global_positioning import (
    DirectionOrdering,
    DirectionOutlierFilter,
)

from .conftest import add_noise, unit
from .multi_view_scenes import positioning_scene


def _directions(
    seed: int, flipped_ratio: float, noise: float = 0.01
) -> tuple[RelativeDirections, np.ndarray]:
    generator = np.random.default_rng(seed)
    scene = positioning_scene(60, 10, generator)
    pairs = scene.pairs(generator, 20)
    directions = scene.directions(pairs)
    if noise > 0.0:
        directions = add_noise(directions, noise, generator)
    is_flipped = generator.random(len(pairs)) < flipped_ratio
    directions[is_flipped] = -directions[is_flipped]
    return RelativeDirections(pairs, directions, 60), is_flipped


@pytest.mark.parametrize("ordering", list(DirectionOrdering))
def test_consistent_directions_are_all_kept(ordering: DirectionOrdering) -> None:
    directions, _ = _directions(0, 0.0, 0.0)
    filtering = DirectionOutlierFilter(ordering_method=ordering)
    np.testing.assert_array_equal(filtering.inconsistencies(directions), 0.0)
    assert np.all(filtering.inlier_mask(directions))


@pytest.mark.parametrize("seed", range(3))
def test_flipped_directions_are_rejected(seed: int) -> None:
    # Measured with the greedy order over seeds 0..4: 4 to 9 of 44 to 72 flipped
    # directions kept and 57 to 92 of about 490 consistent ones rejected, the
    # filter being cautious.
    directions, is_flipped = _directions(seed, 0.1)
    is_kept = DirectionOutlierFilter().inlier_mask(directions)
    assert np.sum(is_kept & is_flipped) <= 0.25 * np.sum(is_flipped)
    assert np.sum(~is_kept & ~is_flipped) <= 0.25 * np.sum(~is_flipped)


def test_a_lower_tolerance_rejects_more() -> None:
    directions, _ = _directions(1, 0.1)
    loose = DirectionOutlierFilter(tolerance=0.16).inlier_mask(directions)
    strict = DirectionOutlierFilter(tolerance=0.04).inlier_mask(directions)
    assert np.all(loose[strict])
    assert np.sum(strict) < np.sum(loose)


def test_the_axes_are_reproducible_by_seed() -> None:
    directions, _ = _directions(2, 0.1)
    first = DirectionOutlierFilter(seed=3).inconsistencies(directions)
    np.testing.assert_array_equal(
        first, DirectionOutlierFilter(seed=3).inconsistencies(directions)
    )


def test_an_acyclic_orientation_is_ordered_without_backward_measurements() -> None:
    pairs = np.array([[0, 1], [1, 2], [0, 2], [3, 2], [3, 0], [4, 3]])
    projections = np.array([0.5, 0.2, 0.7, 0.1, 0.4, 0.3])
    order = DirectionOutlierFilter.ordering(pairs, projections, 5)
    np.testing.assert_array_equal(np.sort(order), np.arange(5))
    assert np.all(order[pairs[:, 1]] > order[pairs[:, 0]])


def test_negative_projections_reverse_the_measurement() -> None:
    pairs = np.array([[0, 1], [1, 2]])
    order = DirectionOutlierFilter.ordering(pairs, np.array([-0.5, -0.5]), 3)
    np.testing.assert_array_equal(order, [2, 1, 0])


def test_the_cheapest_cycle_measurement_points_backward() -> None:
    pairs = np.array([[0, 1], [1, 2], [2, 0]])
    projections = np.array([0.9, 0.8, 0.1])
    order = DirectionOutlierFilter.ordering(pairs, projections, 3)
    np.testing.assert_array_equal(order, [0, 1, 2])


def test_few_measurements_are_kept() -> None:
    directions = RelativeDirections(np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]), 2)
    assert np.all(DirectionOutlierFilter().inlier_mask(directions))


def test_subsets_keep_the_cameras_and_weights() -> None:
    directions = RelativeDirections(
        np.array([[0, 1], [1, 2], [0, 2]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        4,
        np.array([1.0, 2.0, 3.0]),
    )
    subset = directions.subset(np.array([True, False, True]))
    assert subset.camera_count == 4
    np.testing.assert_array_equal(subset.pairs, [[0, 1], [0, 2]])
    np.testing.assert_array_equal(subset.direction_weights, [1.0, 3.0])
    with pytest.raises(ValueError, match="mask"):
        _ = directions.subset(np.array([True]))


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="iterations"):
        _ = DirectionOutlierFilter(iterations=0)
    with pytest.raises(ValueError, match="tolerance"):
        _ = DirectionOutlierFilter(tolerance=0.0)


def test_the_guided_order_keeps_fewer_random_outliers_than_the_greedy_one() -> None:
    # Measured: the greedy order keeps 44 percent of the outliers and the true
    # order 27; the guided one 34 to 37, rejecting no more inliers.
    generator = np.random.default_rng(7)
    scene = positioning_scene(300, 10, generator)
    pairs = scene.pairs(generator, 12)
    directions = add_noise(scene.directions(pairs), 0.01, generator)
    is_outlier = generator.random(len(pairs)) < 0.2
    directions[is_outlier] = unit(generator.normal(size=(int(is_outlier.sum()), 3)))
    measured = RelativeDirections(pairs, directions, 300)
    kept = {
        ordering: DirectionOutlierFilter(ordering_method=ordering).inlier_mask(measured)
        for ordering in DirectionOrdering
    }
    greedy = kept[DirectionOrdering.GREEDY]
    guided = kept[DirectionOrdering.LEAST_ABSOLUTE_DEVIATIONS]
    assert np.mean(guided[is_outlier]) < np.mean(greedy[is_outlier]) - 0.04
    assert np.mean(~guided[~is_outlier]) <= np.mean(~greedy[~is_outlier]) + 0.01
