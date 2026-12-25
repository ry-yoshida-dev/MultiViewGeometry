from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator
from scipy import special

from .correspondence_rows import CorrespondenceRows
from .distance import AlignmentDistance
from .transforms import Similarities


@dataclass(frozen=True)
class SimilarityResidualCalculator(ResidualCalculator):
    """
    Distance of each pair's transformed source point from its target.

    The residual counts three degrees of freedom, which MAGSAC++ uses to marginalize
    the noise scale. Under the Mahalanobis distance a pair whose information is
    singular, such as a fix without a measured height, has fewer, so its distance
    is mapped to the three-dimensional distance with the same tail probability:
    the score of MAGSAC++ and the meaning of a threshold, such as 3σ for 97.1 %,
    then hold for every pair alike. The Euclidean distance always spans three
    dimensions.

    Parameters
    ----------
    distance : AlignmentDistance, default AlignmentDistance.MAHALANOBIS
        The distance to report.
    """

    distance: AlignmentDistance = AlignmentDistance.MAHALANOBIS

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """
        Return the degrees of freedom of a 3D point error.

        Returns
        -------
        int
            3.
        """
        return 3

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the distance of every pair under every transform.

        Parameters
        ----------
        parameters : Float64Array
            Transforms as rows of 13 parameters, shape (K, 13).
        rows : Float64Array
            Pairs laid out by `CorrespondenceRows`, shape (N, 26).

        Returns
        -------
        Float64Array
            Distances in standard deviations or target units, shape (K, N).
        """
        errors = Similarities.from_parameters(parameters).apply(
            CorrespondenceRows.source(rows)
        ) - CorrespondenceRows.target(rows)
        match self.distance:
            case AlignmentDistance.MAHALANOBIS:
                whitened = (
                    CorrespondenceRows.whitening(rows) @ errors[..., np.newaxis]
                )[..., 0]
                return self._in_three_dimensions(
                    np.linalg.norm(whitened, axis=2),
                    CorrespondenceRows.observation_counts(rows),
                )
            case AlignmentDistance.EUCLIDEAN:
                return np.linalg.norm(errors, axis=2)

    @staticmethod
    def _in_three_dimensions(
        distances: Float64Array, observation_counts: Float64Array
    ) -> Float64Array:
        """Map χ distances of fewer degrees of freedom to χ₃ of equal probability."""
        mapped = distances.copy()
        squared_halves = 0.5 * distances**2
        for count in (1.0, 2.0):
            is_counted = np.broadcast_to(
                np.equal(observation_counts, count), distances.shape
            )
            if not bool(np.any(is_counted)):
                continue
            # Invert the smaller tail, so neither end loses precision.
            lower = special.gammainc(0.5 * count, squared_halves)
            upper = special.gammaincc(0.5 * count, squared_halves)
            equivalent = np.where(
                lower < 0.5,
                special.gammaincinv(1.5, np.minimum(lower, 0.5)),
                special.gammainccinv(1.5, np.minimum(upper, 0.5)),
            )
            is_mapped = is_counted & (upper > 0.0)
            mapped = np.where(is_mapped, np.sqrt(2.0 * equivalent), mapped)
        return mapped
