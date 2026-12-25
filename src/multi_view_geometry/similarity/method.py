from __future__ import annotations

from enum import Enum

from .estimator import SimilarityEstimator
from .estimators.closed_form import ClosedFormSimilarityEstimator
from .estimators.mahalanobis import MahalanobisSimilarityEstimator


class SimilarityMethod(Enum):
    """
    Which estimator fits a similarity transform to point pairs.

    Attributes
    ----------
    MAHALANOBIS : SimilarityMethod
        Maximum likelihood under the full 3×3 information of every target, by
        Gauss-Newton from the closed form. The default: exact for anisotropic and
        partial measurements such as GPS, and as fast as the closed form in practice
        (a few steps of a 7×7 system).
    CLOSED_FORM : SimilarityMethod
        Umeyama's or Horn's method with one scalar weight per pair, weaker
        directions of each target filled from the transform and re-solved, then
        finished by Gauss-Newton at the same maximum likelihood. One solve for
        isotropic information; batched, so it also solves the minimal samples of
        sample consensus.
    """

    MAHALANOBIS = "mahalanobis"
    CLOSED_FORM = "closed_form"

    def build(self) -> SimilarityEstimator:
        """
        Return the estimator with its default settings.

        Returns
        -------
        SimilarityEstimator
            The estimator.
        """
        match self:
            case SimilarityMethod.MAHALANOBIS:
                return MahalanobisSimilarityEstimator()
            case SimilarityMethod.CLOSED_FORM:
                return ClosedFormSimilarityEstimator()
