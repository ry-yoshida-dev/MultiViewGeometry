from __future__ import annotations

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra
from ..pose_parameters import PoseParameters

# Largest deviation from orthogonality that one orthonormalization step may leave.
_ORTHOGONALITY_TOLERANCE = 1e-10


class ThreePointAligner:
    """Computes the rigid transform carrying three world points onto three camera points."""

    @staticmethod
    def poses(
        rays: Float64Array, points: Float64Array, depths: Float64Array
    ) -> Float64Array:
        """
        Return the poses mapping the points onto the rays at the given depths.

        With the two edges ``d12 = x1 - x2`` and ``d13 = x1 - x3`` of the world
        triangle and their images ``e12``, ``e13`` in the camera frame, the frames
        ``X = [d12, d13, d12 x d13]`` and ``Y = [e12, e13, e12 x e13]`` satisfy
        ``Y = R X`` for exact depths, so ``R = Y X^-1`` with the adjugate of ``X``,
        followed by one orthonormalization step (Persson and Nordberg, 2018). No
        singular value decomposition is needed. ``X^-1`` loses that precision for
        nearly collinear points, whose rotation then comes from the orthonormal frames
        of the two triangles instead.

        Parameters
        ----------
        rays : Float64Array
            Unit rays with shape (K, 3, 3).
        points : Float64Array
            World points with shape (K, 3, 3).
        depths : Float64Array
            Depths along the rays with shape (K, 3).

        Returns
        -------
        Float64Array
            Poses with shape (K, 12).
        """
        camera = depths[..., np.newaxis] * rays
        world_first = points[:, 0] - points[:, 1]
        world_second = points[:, 0] - points[:, 2]
        world_normal = LinearAlgebra.cross(world_first, world_second)
        camera_first = camera[:, 0] - camera[:, 1]
        camera_second = camera[:, 0] - camera[:, 2]
        camera_normal = LinearAlgebra.cross(camera_first, camera_second)
        # The rows of X^-1 are (d13 x n, n x d12, n) / |n|^2 for n = d12 x d13.
        inverse_rows = (
            np.stack(
                [
                    LinearAlgebra.cross(world_second, world_normal),
                    LinearAlgebra.cross(world_normal, world_first),
                    world_normal,
                ],
                axis=-2,
            )
            / LinearAlgebra.dot(world_normal, world_normal)[:, np.newaxis, np.newaxis]
        )
        columns = np.stack([camera_first, camera_second, camera_normal], axis=-1)
        rotations = LinearAlgebra.orthonormalized(columns @ inverse_rows)
        deviations = np.swapaxes(rotations, -1, -2) @ rotations - np.eye(3)
        is_inexact = ~np.less_equal(
            np.max(np.abs(deviations), axis=(-1, -2)), _ORTHOGONALITY_TOLERANCE
        )
        if np.any(is_inexact):
            rotations[is_inexact] = ThreePointAligner._frames(
                camera_first[is_inexact], camera_normal[is_inexact]
            ) @ np.swapaxes(
                ThreePointAligner._frames(
                    world_first[is_inexact], world_normal[is_inexact]
                ),
                -1,
                -2,
            )
        translations = np.mean(camera, axis=1) - np.squeeze(
            rotations @ np.mean(points, axis=1)[..., np.newaxis], -1
        )
        return PoseParameters.pack(rotations, translations)

    @staticmethod
    def _frames(edges: Float64Array, normals: Float64Array) -> Float64Array:
        """Return the orthonormal axes, as columns, along edges and normals, (K, 3, 3)."""
        firsts = edges / LinearAlgebra.norms(edges)[:, np.newaxis]
        # The rounded normal of a thin triangle is not quite across its edge.
        across = normals - LinearAlgebra.dot(normals, firsts)[:, np.newaxis] * firsts
        thirds = across / LinearAlgebra.norms(across)[:, np.newaxis]
        return np.stack([firsts, LinearAlgebra.cross(thirds, firsts), thirds], axis=-1)
