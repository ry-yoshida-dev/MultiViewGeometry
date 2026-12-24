from __future__ import annotations

from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..decomposer import HomographyDecomposer
from ..planar_poses import PlanarPoses


class MalisVargasHomographyDecomposer(HomographyDecomposer):
    """
    Analytic splits from ``S = H^T H - I`` (Malis and Vargas, 2007).

    With ``H`` scaled so that its middle singular value is 1, the two normals are
    read off the row of ``S`` with the largest diagonal entry and the square roots
    of the opposites of its principal minors, with the signs of the other minors;
    the translations follow from the normals and the trace of ``S``, and each
    rotation is ``H (I - 2 t* n^T / v)``. The formulas and their sign conventions
    follow COLMAP. Homographies with ``det H < 0``, whose plane separates the
    cameras, have no split by this method.
    """

    @override
    def decompose(self, matrices: Float64Array) -> PlanarPoses:
        """
        Return the four splits of each oriented homography (K, 3, 3).

        Pure rotations, where ``S`` vanishes, give no finite split.
        """
        count = len(matrices)
        values = np.linalg.svd(matrices, compute_uv=False)
        scaled = matrices / values[:, 1, np.newaxis, np.newaxis]
        s = np.swapaxes(scaled, -1, -2) @ scaled - np.eye(3)
        s00, s01, s02 = s[:, 0, 0], s[:, 0, 1], s[:, 0, 2]
        s11, s12, s22 = s[:, 1, 1], s[:, 1, 2], s[:, 2, 2]
        m00 = s12 * s12 - s11 * s22
        m11 = s02 * s02 - s00 * s22
        m22 = s01 * s01 - s00 * s11
        root00 = np.sqrt(np.maximum(m00, 0.0))
        root11 = np.sqrt(np.maximum(m11, 0.0))
        root22 = np.sqrt(np.maximum(m22, 0.0))
        e01 = self._signs(s12 * s02 - s01 * s22)
        e12 = self._signs(s01 * s02 - s00 * s12)
        e02 = self._signs(s11 * s02 - s01 * s12)
        diagonal = np.stack([s00, s11, s22], axis=-1)
        index = np.argmax(np.abs(diagonal), axis=-1)
        # The unnormalized normals of each choice of row, (K, 3) for rows 0, 1, 2.
        first_by_row = np.stack(
            [
                np.stack([s00, s01 + root22, s02 + e12 * root11], -1),
                np.stack([s01 + root22, s11, s12 - e02 * root00], -1),
                np.stack([s02 + e01 * root11, s12 + root00, s22], -1),
            ],
            axis=1,
        )
        second_by_row = np.stack(
            [
                np.stack([s00, s01 - root22, s02 - e12 * root11], -1),
                np.stack([s01 - root22, s11, s12 + e02 * root00], -1),
                np.stack([s02 - e01 * root11, s12 - root00, s22], -1),
            ],
            axis=1,
        )
        rows = np.arange(count)
        with np.errstate(divide="ignore", invalid="ignore"):
            first = first_by_row[rows, index]
            first /= LinearAlgebra.norms(first)[:, np.newaxis]
            second = second_by_row[rows, index]
            second /= LinearAlgebra.norms(second)[:, np.newaxis]
        trace = s00 + s11 + s22
        v = 2.0 * np.sqrt(np.maximum(1.0 + trace - m00 - m11 - m22, 0.0))
        diagonal_sign = self._signs(diagonal[rows, index])
        r = np.sqrt(np.maximum(2.0 + trace + v, 0.0))
        length = np.sqrt(np.maximum(2.0 + trace - v, 0.0))
        half = (0.5 * length)[:, np.newaxis]
        signed_r = (diagonal_sign * r)[:, np.newaxis]
        first_star = half * (signed_r * second - length[:, np.newaxis] * first)
        second_star = half * (signed_r * first - length[:, np.newaxis] * second)
        normals = np.stack([first, second], axis=1)
        stars = np.stack([first_star, second_star], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            factors = np.eye(3) - (2.0 / v)[:, np.newaxis, np.newaxis, np.newaxis] * (
                stars[..., :, np.newaxis] * normals[..., np.newaxis, :]
            )
        rotations = scaled[:, np.newaxis] @ factors
        translations = np.squeeze(rotations @ stars[..., np.newaxis], -1)
        is_valid = np.greater(LinearAlgebra.determinants(matrices), 0.0)
        invalid = np.where(is_valid, 1.0, np.nan)[:, np.newaxis, np.newaxis]
        return PlanarPoses(
            rotations=np.repeat(rotations, 2, axis=1) * invalid[..., np.newaxis],
            translations=np.stack(
                [
                    translations[:, 0],
                    -translations[:, 0],
                    translations[:, 1],
                    -translations[:, 1],
                ],
                axis=1,
            )
            * invalid,
            normals=np.stack(
                [normals[:, 0], -normals[:, 0], normals[:, 1], -normals[:, 1]], axis=1
            )
            * invalid,
        )

    @staticmethod
    def _signs(values: Float64Array) -> Float64Array:
        # The sign of each value, with +1 for zero, as Malis and Vargas define it.
        return np.where(np.less(values, 0.0), -1.0, 1.0)
