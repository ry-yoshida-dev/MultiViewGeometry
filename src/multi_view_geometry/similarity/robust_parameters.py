from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sample_consensus import (
    ConsensusEvaluator,
    ConsensusSampling,
    SACRunner,
    TerminationCriterion,
)

from ..linear_algebra import LinearAlgebra
from .constraints import AlignmentConstraints
from .distance import AlignmentDistance
from .estimators.closed_form import ClosedFormSimilarityEstimator
from .point_correspondences import PointCorrespondences
from .residual_calculator import SimilarityResidualCalculator
from .solver import SimilaritySolver
from .transform import Similarity


def _termination() -> TerminationCriterion:
    """Return a strict termination for the few pairs of a typical alignment."""
    return TerminationCriterion(confidence=0.9999, max_iterations=10_000)


@dataclass(frozen=True)
class RobustAlignmentParameters:
    """
    Settings of the sample consensus that separates wrong pairs from right ones.

    Wrong GPS fixes, mismatched control points, and misplaced image observations are
    gross errors that least squares cannot absorb; sample consensus finds the
    transform most pairs agree on first.

    Parameters
    ----------
    evaluator : ConsensusEvaluator, default ConsensusEvaluator.MAGSAC_PLUS_PLUS
        How a candidate transform is scored.
    distance : AlignmentDistance, default AlignmentDistance.MAHALANOBIS
        How far a pair lies from a candidate.
    threshold : float, default 3.0
        Largest residual of an inlier: standard deviations for the Mahalanobis
        distance, target units for the Euclidean one. Three standard deviations
        keep 99.73 % of a 1D Gaussian error but only about 97.1 % of a 3D one,
        since the squared Mahalanobis length of a 3D error follows χ² with three
        degrees of freedom (P(χ²₃ ≤ 9) ≈ 0.971).
    sampling : ConsensusSampling, default ConsensusSampling.UNIFORM
        Which pairs form the minimal samples; PROSAC draws the pairs of most
        information first.
    termination : TerminationCriterion, default confidence 0.9999, 10,000 iterations
        When sampling stops.
    closed_form : ClosedFormSimilarityEstimator, default ClosedFormSimilarityEstimator()
        Solver of the minimal samples and weighted refits.
    seed : int | None, default 0
        Seed of the sampling; ``None`` for a fresh one each run.

    Raises
    ------
    ValueError
        If ``threshold`` is not positive and finite.
    """

    evaluator: ConsensusEvaluator = ConsensusEvaluator.MAGSAC_PLUS_PLUS
    distance: AlignmentDistance = AlignmentDistance.MAHALANOBIS
    threshold: float = 3.0
    sampling: ConsensusSampling = ConsensusSampling.UNIFORM
    termination: TerminationCriterion = field(default_factory=_termination)
    closed_form: ClosedFormSimilarityEstimator = field(
        default_factory=ClosedFormSimilarityEstimator
    )
    seed: int | None = 0

    def __post_init__(self) -> None:
        """Validate the threshold."""
        if not (np.isfinite(self.threshold) and self.threshold > 0.0):
            raise ValueError(
                f"threshold must be positive and finite, got {self.threshold}"
            )

    def build_runner(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> SACRunner[PointCorrespondences, Similarity]:
        """
        Assemble the sample consensus for pairs.

        Parameters
        ----------
        correspondences : PointCorrespondences
            The pairs; PROSAC samples those with the most information first.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        SACRunner[PointCorrespondences, Similarity]
            The runner; its ``try_run`` returns ``None`` when no sample determines a
            transform.
        """
        total_information = LinearAlgebra.einsum("nii->n", correspondences.information)
        return SACRunner(
            solver=SimilaritySolver(constraints, self.closed_form),
            residual_calculator=SimilarityResidualCalculator(self.distance),
            evaluator_config=self.evaluator.build(self.threshold),
            sampler=self.sampling.build(np.argsort(-total_information, kind="stable")),
            termination=self.termination,
            seed=self.seed,
        )
