from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator

from .correspondence_rows import CorrespondenceRows
from .distance import AlignmentDistance
from .transforms import Similarities


@dataclass(frozen=True)
class SimilarityResidualCalculator(ResidualCalculator):
    """
    Distance of each pair's transformed source point from its target.

    The residual always counts three degrees of freedom, which MAGSAC++ uses to
    marginalize the noise scale. A pair whose information is singular, such as a fix
    without a measured height, has fewer under the Mahalanobis distance but is scored
    as if it had three, which makes MAGSAC++ slightly more tolerant of it;
    classification by the threshold is unaffected.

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
                return np.linalg.norm(whitened, axis=2)
            case AlignmentDistance.EUCLIDEAN:
                return np.linalg.norm(errors, axis=2)
