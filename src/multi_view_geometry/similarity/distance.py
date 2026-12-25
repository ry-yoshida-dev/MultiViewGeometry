from __future__ import annotations

from enum import Enum


class AlignmentDistance(Enum):
    """
    How far a pair lies from a candidate similarity, for inlier classification.

    Attributes
    ----------
    MAHALANOBIS : AlignmentDistance
        Length of the error in standard deviations of the target's information. The
        default: one threshold, such as 3, suits pairs of any accuracy and any unit,
        and an unmeasured direction, such as the height of a fix without altitude,
        counts for nothing.
    EUCLIDEAN : AlignmentDistance
        Length of the error in target units, such as meters, whatever the accuracy of
        the target, including its unmeasured directions.
    """

    MAHALANOBIS = "mahalanobis"
    EUCLIDEAN = "euclidean"

    @property
    def is_scale_free(self) -> bool:
        """
        Whether the threshold is in standard deviations rather than target units.

        Returns
        -------
        bool
            ``True`` only for the Mahalanobis distance.
        """
        match self:
            case AlignmentDistance.MAHALANOBIS:
                return True
            case AlignmentDistance.EUCLIDEAN:
                return False
