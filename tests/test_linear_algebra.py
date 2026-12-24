import numpy as np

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
