from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator

from .epipolar_distance import EpipolarDistance
from .epipolar_terms import EpipolarTerms


@dataclass(frozen=True)
class EpipolarResidualCalculator(ResidualCalculator):
    """
    Distance of ray pairs to the epipolar constraint, on the unit sphere.

    The residual is the rotation of the two rays, in radians, that brings them onto
    a common epipolar plane: exactly, or to first order by the Sampson distance.
    Divide a pixel threshold by the focal length to compare.

    Parameters
    ----------
    distance : EpipolarDistance, default EpipolarDistance.ANGULAR
        The epipolar distance to report.
    """

    distance: EpipolarDistance = EpipolarDistance.ANGULAR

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

    def signed(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the signed distances with shape (K, N), for least squares.

        Correspondences whose distance is undefined, with both rays along the
        translation, get zero if they satisfy the constraint and ``inf`` otherwise.
        """
        return EpipolarTerms.from_poses(parameters, rows).distances(self.distance)
