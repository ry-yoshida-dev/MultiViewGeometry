from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray

from .constraints import AlignmentConstraints
from .estimator import SimilarityEstimator
from .estimators.closed_form import ClosedFormSimilarityEstimator
from .estimators.mahalanobis import MahalanobisSimilarityEstimator
from .method import SimilarityMethod
from .point_correspondences import PointCorrespondences
from .result import AlignmentResult
from .robust_parameters import RobustAlignmentParameters


@dataclass(frozen=True)
class SimilarityAligner:
    """
    Aligns source points, such as a reconstruction, to measured target positions.

    Parameters
    ----------
    method : SimilarityMethod, default SimilarityMethod.MAHALANOBIS
        Estimator of the transform from the inliers.
    mahalanobis : MahalanobisSimilarityEstimator, default MahalanobisSimilarityEstimator()
        Settings of `SimilarityMethod.MAHALANOBIS`.
    closed_form : ClosedFormSimilarityEstimator, default ClosedFormSimilarityEstimator()
        Settings of `SimilarityMethod.CLOSED_FORM`.
    constraints : AlignmentConstraints, default AlignmentConstraints()
        Which transforms are allowed.
    robust : RobustAlignmentParameters | None, default None
        Sample consensus run first to reject wrong pairs, after which the estimator
        refits the transform to the inliers; ``None`` trusts every pair.
    """

    method: SimilarityMethod = SimilarityMethod.MAHALANOBIS
    mahalanobis: MahalanobisSimilarityEstimator = field(
        default_factory=MahalanobisSimilarityEstimator
    )
    closed_form: ClosedFormSimilarityEstimator = field(
        default_factory=ClosedFormSimilarityEstimator
    )
    constraints: AlignmentConstraints = field(default_factory=AlignmentConstraints)
    robust: RobustAlignmentParameters | None = None

    @property
    def estimator(self) -> SimilarityEstimator:
        """
        Return the estimator of the chosen method.

        Returns
        -------
        SimilarityEstimator
            ``mahalanobis`` or ``closed_form``.
        """
        match self.method:
            case SimilarityMethod.MAHALANOBIS:
                return self.mahalanobis
            case SimilarityMethod.CLOSED_FORM:
                return self.closed_form

    def align(self, correspondences: PointCorrespondences) -> AlignmentResult:
        """
        Fit the transform to the pairs, rejecting wrong ones first when robust.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.

        Returns
        -------
        AlignmentResult
            The transform and the error of every pair.

        Raises
        ------
        ValueError
            If the pairs do not determine a transform, or, when robust, there are
            fewer pairs than a minimal sample or no sample determines a transform.
        """
        if self.robust is None:
            is_inlier = np.ones(correspondences.count, dtype=np.bool_)
        else:
            is_inlier = self._consensus_inliers(self.robust, correspondences)
        estimator = self.estimator
        similarity = estimator.solve(
            correspondences.subset(is_inlier), self.constraints
        )
        return AlignmentResult.from_fit(
            similarity,
            correspondences,
            is_inlier,
            self.constraints,
            estimator.condition_limit,
        )

    def _consensus_inliers(
        self,
        robust: RobustAlignmentParameters,
        correspondences: PointCorrespondences,
    ) -> BoolArray:
        """Return the pairs that agree with the consensus transform."""
        sample_size = self.constraints.minimal_sample_size
        if correspondences.count < sample_size:
            raise ValueError(
                f"at least {sample_size} pairs are needed, got {correspondences.count}"
            )
        runner = robust.build_runner(correspondences, self.constraints)
        result = runner.try_run(correspondences)
        if result is None:
            raise ValueError("no sample of the pairs determines a transform")
        return result.is_inlier
