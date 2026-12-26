from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray

from .constraints import AlignmentConstraints
from .estimator import SimilarityEstimator
from .estimators.mahalanobis import MahalanobisSimilarityEstimator
from .point_correspondences import PointCorrespondences
from .result import AlignmentResult
from .robust_parameters import RobustAlignmentParameters


@dataclass(frozen=True)
class SimilarityAligner:
    """
    Aligns source points, such as a reconstruction, to measured target positions.

    Parameters
    ----------
    estimator : SimilarityEstimator, default MahalanobisSimilarityEstimator()
        Estimator of the transform from the inliers, such as
        `ClosedFormSimilarityEstimator`, or `SimilarityMethod.build` by name.
    constraints : AlignmentConstraints, default AlignmentConstraints()
        Which transforms are allowed.
    robust : RobustAlignmentParameters | None, default None
        Sample consensus run first to reject wrong pairs, after which the estimator
        refits the transform to the inliers; ``None`` trusts every pair.
    """

    estimator: SimilarityEstimator = field(
        default_factory=MahalanobisSimilarityEstimator
    )
    constraints: AlignmentConstraints = field(default_factory=AlignmentConstraints)
    robust: RobustAlignmentParameters | None = None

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
        similarity = self.estimator.solve(
            correspondences.subset(is_inlier), self.constraints
        )
        return AlignmentResult.from_fit(
            similarity,
            correspondences,
            is_inlier,
            self.constraints,
            self.estimator.condition_limit,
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
        runner = robust.build_runner(self.constraints)
        result = runner.try_run(
            correspondences, ordering=robust.sampling_order(correspondences)
        )
        if result is None:
            raise ValueError("no sample of the pairs determines a transform")
        return result.is_inlier
