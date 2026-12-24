import numpy as np

from multi_view_geometry.ray_conditioning import RayConditioning

from .conftest import unit


def test_whitened_rays_have_identity_moments() -> None:
    generator = np.random.default_rng(0)
    narrow = unit(
        np.concatenate(
            [generator.uniform(-1e-3, 1e-3, (30, 2)), np.ones((30, 1))], axis=-1
        )
    )
    wide = unit(generator.normal(size=(30, 3)))
    rays = np.stack([narrow, wide])
    weights = generator.uniform(0.5, 2.0, (2, 30))
    transforms, inverses = RayConditioning.whitening(rays, weights)
    np.testing.assert_allclose(
        transforms @ inverses, np.broadcast_to(np.eye(3), (2, 3, 3)), atol=1e-9
    )
    np.testing.assert_allclose(transforms, np.swapaxes(transforms, -1, -2))
    whitened = rays @ transforms
    moments = (np.swapaxes(whitened, -1, -2) * weights[:, np.newaxis]) @ whitened
    moments /= np.sum(weights, axis=-1)[:, np.newaxis, np.newaxis]
    np.testing.assert_allclose(
        moments, np.broadcast_to(np.eye(3), (2, 3, 3)), atol=1e-8
    )


def test_rays_in_a_plane_keep_a_finite_transform() -> None:
    angles = np.linspace(0.0, 1.0, 10)
    rays = np.stack([np.cos(angles), np.sin(angles), np.zeros(10)], axis=-1)
    transforms, inverses = RayConditioning.whitening(rays[np.newaxis], np.ones((1, 10)))
    assert np.all(np.isfinite(transforms))
    assert np.all(np.isfinite(inverses))
