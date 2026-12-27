from __future__ import annotations

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra

_SMALLEST_DENOMINATOR = 1e-6
"""Replacement of a vanishing denominator, as in GLOMAP."""


class FetzerResidualCalculator:
    """
    Computes the residuals of focal lengths against fundamental matrices, after Fetzer et al.

    For a fundamental matrix ``F`` with ``x_1^T F x_0 = 0`` and calibrations of
    unit focal length that hold only the principal points,
    ``G = K_1^T F K_0`` has the singular value decomposition ``U S V^T``. The
    Kruppa equations written with it give, for each image, the squared focal
    length that the other image's focal length implies, as a ratio of two
    expressions linear in that squared focal length (Fetzer, Kreis, and Stricker,
    "Stable Intrinsic Auto-Calibration from Fundamental Matrices of Devices with
    Uncorrelated Camera Parameters", WACV 2020). The residuals are the relative
    differences ``(f_0² − K_0) / f_0²`` and ``(f_1² − K_1) / f_1²``, as GLOMAP's
    view graph calibration minimizes them (glomap/estimators/cost_function.h,
    ``FetzerFocalLengthCost``). The coefficients depend only on ``F`` and the
    principal points and are computed once.
    """

    @staticmethod
    def coefficients(
        fundamentals: Float64Array,
        first_principal_points: Float64Array,
        second_principal_points: Float64Array,
    ) -> Float64Array:
        """
        Return the coefficients of the residuals of each pair, (P, 2, 4).

        Parameters
        ----------
        fundamentals : Float64Array
            Fundamental matrices in pixels with ``x_1^T F x_0 = 0``, (P, 3, 3).
        first_principal_points, second_principal_points : Float64Array
            Principal points of the first and second image of each pair, (P, 2).
        """
        count = len(fundamentals)
        first = np.tile(np.eye(3), (count, 1, 1))
        first[:, :2, 2] = first_principal_points
        second = np.tile(np.eye(3), (count, 1, 1))
        second[:, :2, 2] = second_principal_points
        reduced = np.swapaxes(second, 1, 2) @ fundamentals @ first
        left, values, right_transposed = LinearAlgebra.svd(reduced)
        right = np.swapaxes(right_transposed, 1, 2)
        first_value, second_value = values[:, 0], values[:, 1]
        u0, u1 = left[:, :, 0], left[:, :, 1]
        v0, v1 = right[:, :, 0], right[:, :, 1]
        ai = np.stack(
            [
                first_value**2 * (v0[:, 0] ** 2 + v0[:, 1] ** 2),
                first_value
                * second_value
                * (v0[:, 0] * v1[:, 0] + v0[:, 1] * v1[:, 1]),
                second_value**2 * (v1[:, 0] ** 2 + v1[:, 1] ** 2),
            ],
            axis=1,
        )
        aj = np.stack(
            [
                u1[:, 0] ** 2 + u1[:, 1] ** 2,
                -(u0[:, 0] * u1[:, 0] + u0[:, 1] * u1[:, 1]),
                u0[:, 0] ** 2 + u0[:, 1] ** 2,
            ],
            axis=1,
        )
        bi = np.stack(
            [
                first_value**2 * v0[:, 2] ** 2,
                first_value * second_value * v0[:, 2] * v1[:, 2],
                second_value**2 * v1[:, 2] ** 2,
            ],
            axis=1,
        )
        bj = np.stack([u1[:, 2] ** 2, -(u0[:, 2] * u1[:, 2]), u0[:, 2] ** 2], axis=1)

        def products(u: int, v: int) -> Float64Array:
            return np.stack(
                [
                    ai[:, u] * aj[:, v] - ai[:, v] * aj[:, u],
                    ai[:, u] * bj[:, v] - ai[:, v] * bj[:, u],
                    bi[:, u] * aj[:, v] - bi[:, v] * aj[:, u],
                    bi[:, u] * bj[:, v] - bi[:, v] * bj[:, u],
                ],
                axis=1,
            )

        return np.stack([products(1, 0), products(2, 1)], axis=1)

    @staticmethod
    def residuals(
        coefficients: Float64Array,
        first_focals: Float64Array,
        second_focals: Float64Array,
    ) -> Float64Array:
        """
        Return the two residuals of each pair, (P, 2).

        Parameters
        ----------
        coefficients : Float64Array
            Coefficients from :meth:`coefficients`, (P, 2, 4).
        first_focals, second_focals : Float64Array
            Focal lengths in pixels of the first and second image, (P,).
        """
        first_squared = first_focals**2
        second_squared = second_focals**2
        d01 = coefficients[:, 0]
        d12 = coefficients[:, 1]
        first_denominator = second_squared * d01[:, 0] + d01[:, 1]
        second_denominator = first_squared * d12[:, 0] + d12[:, 2]
        first_denominator = np.where(
            np.equal(first_denominator, 0.0), _SMALLEST_DENOMINATOR, first_denominator
        )
        second_denominator = np.where(
            np.equal(second_denominator, 0.0), _SMALLEST_DENOMINATOR, second_denominator
        )
        first_implied = -(second_squared * d01[:, 2] + d01[:, 3]) / first_denominator
        second_implied = -(first_squared * d12[:, 1] + d12[:, 3]) / second_denominator
        return np.stack(
            [
                (first_squared - first_implied) / first_squared,
                (second_squared - second_implied) / second_squared,
            ],
            axis=1,
        )
