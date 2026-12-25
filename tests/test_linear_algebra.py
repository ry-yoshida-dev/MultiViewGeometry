import numpy as np
import pytest

from multi_view_geometry.linear_algebra import LinearAlgebra

from .conftest import unit


def test_tangent_bases_complete_right_handed_frames() -> None:
    generator = np.random.default_rng(0)
    units = unit(generator.normal(size=(50, 3)))
    units[:3] = np.eye(3)
    bases = LinearAlgebra.tangent_bases(units)
    first, second = bases[..., 0], bases[..., 1]
    frames = np.stack([first, second, units], axis=-1)
    np.testing.assert_allclose(
        np.swapaxes(frames, -1, -2) @ frames,
        np.broadcast_to(np.eye(3), (50, 3, 3)),
        atol=1e-15,
    )
    np.testing.assert_allclose(LinearAlgebra.determinants(frames), 1.0)
    np.testing.assert_allclose(np.cross(units, first), second, atol=1e-15)


def test_regular_solve_matches_numpy_on_regular_systems() -> None:
    generator = np.random.default_rng(1)
    matrices = generator.normal(size=(20, 10, 10))
    right_hand_sides = generator.normal(size=(20, 10, 2))
    for maximum_condition in (None, 1e14):
        solutions, is_regular = LinearAlgebra.regular_solve(
            matrices, right_hand_sides, maximum_condition
        )
        assert np.all(is_regular)
        np.testing.assert_allclose(
            solutions, np.linalg.solve(matrices, right_hand_sides), rtol=1e-12
        )


def test_regular_solve_skips_numerically_singular_systems() -> None:
    # Rank-deficient matrices at a large scale: rounding leaves their determinants
    # nonzero, but they are singular to working precision.
    generator = np.random.default_rng(2)
    factors = generator.normal(size=(50, 10, 6))
    matrices = 1e16 * factors @ np.swapaxes(factors, -1, -2)
    matrices[:, -1] = np.eye(10)[-1]
    right_hand_sides = generator.normal(size=(50, 10, 1))
    _, is_regular = LinearAlgebra.regular_solve(
        matrices, right_hand_sides, maximum_condition=1e14
    )
    assert not np.any(is_regular)


def test_regular_solve_rejects_a_condition_bound_below_one() -> None:
    with pytest.raises(ValueError, match="maximum_condition"):
        _ = LinearAlgebra.regular_solve(np.eye(2), np.ones((2, 1)), 0.5)


def test_symmetric_inverses_match_numpy() -> None:
    generator = np.random.default_rng(3)
    factors = generator.normal(size=(50, 3, 3))
    matrices = factors @ np.swapaxes(factors, -1, -2) + 0.1 * np.eye(3)
    inverses, determinants = LinearAlgebra.symmetric_inverses(matrices)
    np.testing.assert_allclose(inverses, np.linalg.inv(matrices), rtol=1e-9)
    np.testing.assert_allclose(
        determinants, LinearAlgebra.determinants(matrices), rtol=1e-9
    )
    singular, zero = LinearAlgebra.symmetric_inverses(np.zeros((1, 3, 3)))
    assert zero[0] == 0.0
    assert not np.any(np.isfinite(singular))
