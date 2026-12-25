from __future__ import annotations

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra
from ..ray_conditioning import RayConditioning


class EpipolarFit:
    """
    Rank-two epipolar matrix of corresponding rays, by the normalized eight-point method.

    Unlike an essential matrix, the fit does not force two equal singular
    values, so rays computed with wrong focal lengths still give the matrix
    that their pixels satisfy: mapped through the calibrations used, it is the
    fundamental matrix that :class:`FocalCalibrator` needs. The rays are whitened
    first (:class:`RayConditioning`), Hartley's normalization on the sphere, and
    the smallest singular value of the fit is set to zero.
    """

    @staticmethod
    def fit(first_rays: Float64Array, second_rays: Float64Array) -> Float64Array:
        """
        Return the matrix ``M`` minimizing ``Σ (y^T M x)²`` with rank two, (3, 3).

        Parameters
        ----------
        first_rays, second_rays : Float64Array
            Corresponding unit rays ``x`` and ``y`` of the two cameras, (N, 3),
            at least eight in general position.

        Raises
        ------
        ValueError
            If the shapes disagree or there are fewer than eight pairs.
        """
        if first_rays.shape != second_rays.shape or first_rays.shape[1:] != (3,):
            raise ValueError("Invalid rays: must have matching shapes (N, 3).")
        if len(first_rays) < 8:
            raise ValueError(
                f"Invalid rays: need at least 8 pairs, got {len(first_rays)}."
            )
        weights = np.ones((1, len(first_rays)))
        first_transform, _ = RayConditioning.whitening(first_rays[np.newaxis], weights)
        second_transform, _ = RayConditioning.whitening(
            second_rays[np.newaxis], weights
        )
        first = (first_rays @ np.swapaxes(first_transform, 1, 2)).reshape(-1, 3)
        second = (second_rays @ np.swapaxes(second_transform, 1, 2)).reshape(-1, 3)
        rows = np.reshape(second[:, :, np.newaxis] * first[:, np.newaxis, :], (-1, 9))
        # With eight pairs only the full factorization holds the null vector.
        _, _, right = LinearAlgebra.svd(rows, is_full=len(rows) < 9)
        matrix = np.reshape(right[-1:], (1, 3, 3))
        left, values, right = LinearAlgebra.svd(matrix)
        values[:, 2] = 0.0
        conditioned = (left * values[:, np.newaxis, :]) @ right
        result = np.reshape(
            np.swapaxes(second_transform, 1, 2) @ conditioned @ first_transform, (3, 3)
        )
        return result / float(np.linalg.norm(result))
