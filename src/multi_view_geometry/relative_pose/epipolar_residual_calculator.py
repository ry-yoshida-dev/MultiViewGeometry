from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator

from ..pose_parameters import PoseParameters
from .essential_matrices import EssentialMatrices


@dataclass(frozen=True)
class EpipolarResidualCalculator(ResidualCalculator):
    """
    Sampson distance of ray pairs to the epipolar constraint, on the unit sphere.

    The epipolar error ``second @ E @ first`` is divided by its gradient with
    respect to both rays within their tangent planes, so the residual approximates
    the smallest total rotation of the two rays, in radians, that satisfies the
    constraint. Divide a pixel threshold by the focal length to compare.
    """

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """Return 1: the distance to the epipolar constraint, a single scalar equation."""
        return 1

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the distances with shape (K, N) for poses (K, 12) and rows (N, 6).
        """
        return np.abs(self.signed(parameters, rows))

    @staticmethod
    def signed(parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the signed distances with shape (K, N), for least squares.

        Correspondences whose distance is undefined get ``inf``.
        """
        matrices = EssentialMatrices.from_poses(
            PoseParameters.rotations(parameters),
            PoseParameters.translations(parameters),
        )
        first = rows[:, :3]
        second = rows[:, 3:]
        mapped_first = first @ np.swapaxes(matrices, -1, -2)
        mapped_second = second @ matrices
        errors = np.sum(second * mapped_first, axis=-1)
        first_gradients = mapped_second - (
            np.sum(first * mapped_second, axis=-1, keepdims=True) * first
        )
        second_gradients = mapped_first - (
            np.sum(second * mapped_first, axis=-1, keepdims=True) * second
        )
        norms = np.sqrt(
            np.sum(first_gradients**2, axis=-1) + np.sum(second_gradients**2, axis=-1)
        )
        is_defined = np.greater(norms, 0.0)
        quotients = errors / np.where(is_defined, norms, 1.0)
        undefined = np.where(np.equal(errors, 0.0), 0.0, np.inf)
        return np.where(is_defined, quotients, undefined)
