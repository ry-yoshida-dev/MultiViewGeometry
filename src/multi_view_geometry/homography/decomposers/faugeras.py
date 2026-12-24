from __future__ import annotations

from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..decomposer import HomographyDecomposer
from ..planar_poses import PlanarPoses

# Signs (e1, e3) of the first and third components of the normal in the frame of
# the singular vectors, one pair per split.
_FIRST_SIGNS = np.array([1.0, -1.0, 1.0, -1.0])
_THIRD_SIGNS = np.array([1.0, -1.0, -1.0, 1.0])


class FaugerasHomographyDecomposer(HomographyDecomposer):
    """
    Splits by the singular value decomposition of the homography (Faugeras and Lustman, 1988).

    With ``H / s2 = U diag(d1, 1, d3) V^T`` and ``s = det U det V``, the split
    ``diag(d1, 1, d3) = s R' + t' n'^T`` has the normal ``n' = (x1, 0, x3)`` with
    ``x1^2 = (d1^2 - 1) / (d1^2 - d3^2)`` and ``x3^2 = (1 - d3^2) / (d1^2 - d3^2)``,
    the rotation ``R'`` about the second axis by the angle whose cosine is
    ``d3 x1^2 + s d1 x3^2`` and sine ``(d1 - s d3) x1 x3`` (a half turn composed with
    it when ``s = -1``), and the translation ``(d1 - s d3) (x1, 0, -s x3)``. Then
    ``R = s U R' V^T``, ``t = U t'`` and ``n = V n'``, for the four signs of
    ``(x1, x3)``. Every difference of singular values is taken from the singular
    values themselves, so a nearly pure rotation keeps its relative precision.
    """

    @override
    def decompose(self, matrices: Float64Array) -> PlanarPoses:
        """
        Return the four splits of each oriented homography (K, 3, 3).

        Equal first and third singular values, a pure rotation, give the rotation
        with a zero translation and an arbitrary normal.
        """
        left, values, right = LinearAlgebra.svd(matrices)
        middle = values[:, 1]
        largest = values[:, 0] / middle
        smallest = values[:, 2] / middle
        above = (values[:, 0] - middle) / middle
        below = (middle - values[:, 2]) / middle
        spread = above + below
        signs = LinearAlgebra.determinants(left) * LinearAlgebra.determinants(right)
        is_rotation = np.less_equal(spread, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            denominators = spread * (largest + smallest)
            first = np.sqrt(np.maximum(above * (largest + 1.0) / denominators, 0.0))
            third = np.sqrt(np.maximum(below * (1.0 + smallest) / denominators, 0.0))
        first = np.where(is_rotation, 1.0, first)
        third = np.where(is_rotation, 0.0, third)
        x1 = first[:, np.newaxis] * _FIRST_SIGNS
        x3 = third[:, np.newaxis] * _THIRD_SIGNS
        d1 = largest[:, np.newaxis]
        d3 = smallest[:, np.newaxis]
        s = signs[:, np.newaxis]
        cosines = d3 * x1 * x1 + s * d1 * x3 * x3
        scales = d1 - s * d3
        sines = scales * x1 * x3
        local = np.zeros((len(matrices), 4, 3, 3))
        local[..., 0, 0] = cosines
        local[..., 0, 2] = -s * sines
        local[..., 1, 1] = s
        local[..., 2, 0] = sines
        local[..., 2, 2] = s * cosines
        rotations = (
            s[..., np.newaxis, np.newaxis]
            * (left[:, np.newaxis] @ local)
            @ right[:, np.newaxis]
        )
        local_translations = np.stack(
            [scales * x1, np.zeros_like(x1), -s * scales * x3], axis=-1
        )
        translations = local_translations @ np.swapaxes(left, -1, -2)
        local_normals = np.stack([x1, np.zeros_like(x1), x3], axis=-1)
        normals = local_normals @ right
        return PlanarPoses(
            rotations=rotations, translations=translations, normals=normals
        )
