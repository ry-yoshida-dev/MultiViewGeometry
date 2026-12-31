from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from sample_consensus import ResidualCalculator

from .distance import HomographyDistance
from .transfer import HomographyTransfer


@dataclass(frozen=True)
class HomographyResidualCalculator(ResidualCalculator):
    """
    Distance of ray pairs to a homography, on the unit sphere.

    The residual is an angle in radians between the second ray and the first ray
    mapped by the homography: whitened for noise on both rays, or exact for noise
    on the second only. A ray mapped behind the camera gets a large residual.
    Divide a pixel threshold by the focal length to compare.

    Parameters
    ----------
    distance : HomographyDistance, default HomographyDistance.SAMPSON
        The distance to report.
    """

    distance: HomographyDistance = HomographyDistance.SAMPSON

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """Return 2: the error of a mapped ray spans the tangent plane of the sphere."""
        return 2

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the distances with shape (K, N) for homographies (K, 9) and rows (N, 6).
        """
        return HomographyTransfer.from_rows(rows).distances(
            parameters.reshape(-1, 3, 3), self.distance
        )
