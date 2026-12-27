from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np

from ..constraints import AlignmentConstraints
from ..estimator import SimilarityEstimator
from ..gauss_newton_refiner import GaussNewtonSimilarityRefiner
from ..point_correspondences import PointCorrespondences
from ..transform import Similarity
from ..transforms import Similarities
from .closed_form import ClosedFormSimilarityEstimator


@dataclass(frozen=True)
class MahalanobisSimilarityEstimator(SimilarityEstimator):
    """
    Maximum-likelihood alignment under the full covariance of every target.

    It minimizes the sum of squared Mahalanobis distances
    ``Σ eᵢᵀ Ωᵢ eᵢ`` with ``eᵢ = s R xᵢ + t − yᵢ``, the maximum-likelihood transform
    when each target is Gaussian with information ``Ωᵢ``: a GPS height half as
    accurate as its position, or a fix without height, pulls the solution only as
    much as it deserves. No closed form exists for anisotropic weights, so
    `GaussNewtonSimilarityRefiner` refines the start of the closed form, whose re-solves
    head for the same maximum likelihood, so any set of pairs whose information
    determines the transform can be solved, such as two full control points with
    several horizontal-only ones, or levelled heights without positions. When the
    closed form has converged, one linearization confirms it; otherwise
    Gauss-Newton finishes it. For isotropic information it returns the closed-form
    solution.

    The Levenberg-Marquardt of `WeightedModelRefiner` is not used: it fits
    scalar-weighted rows of sample consensus from several minimal-sample starts,
    while this fit has one start, already near the optimum; its damping regularizes
    a singular normal matrix silently, while this estimator must report that the
    information leaves a direction of the transform free; and it linearizes at the
    raw parameters, which loses precision for Earth-centred coordinates. The
    Gauss-Newton here shares `SimilarityLinearization` with the closed form and the
    covariance of `AlignmentResult` instead.

    Parameters
    ----------
    initializer : ClosedFormSimilarityEstimator, default ClosedFormSimilarityEstimator()
        Closed-form solver of the starting transform.
    max_iterations : int, default 50
        Largest number of Gauss-Newton steps.
    decrement_tolerance : float, default 1e-6
        Largest Newton decrement at convergence, in standard deviations of the
        estimate (see `GaussNewtonSimilarityRefiner`).
    condition_limit : float, default 1e12
        Largest condition number of the normal matrix after Jacobi equilibration,
        which removes the disparity of units between rotation, scale, and
        translation; above it the information does not determine the transform.

    Raises
    ------
    ValueError
        If ``max_iterations`` is negative, ``decrement_tolerance`` is not positive,
        or ``condition_limit`` is not greater than 1.
    """

    initializer: ClosedFormSimilarityEstimator = field(
        default_factory=ClosedFormSimilarityEstimator
    )
    max_iterations: int = 50
    decrement_tolerance: float = 1e-6
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        _ = self.refiner

    @property
    def refiner(self) -> GaussNewtonSimilarityRefiner:
        """
        Return the Gauss-Newton of these settings.

        Returns
        -------
        GaussNewtonSimilarityRefiner
            Refinement with ``max_iterations``, ``decrement_tolerance``, and
            ``condition_limit``.
        """
        return GaussNewtonSimilarityRefiner(
            self.max_iterations, self.decrement_tolerance, self.condition_limit
        )

    @override
    def solve(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate the maximum-likelihood transform.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        Similarity
            The transform from source to target.

        Raises
        ------
        ValueError
            If there are too few pairs, they do not determine a transform, their
            information leaves a direction of the transform undetermined, or
            Gauss-Newton has not converged within ``max_iterations``.
        """
        initial = self.initializer.initial_transform(correspondences, constraints)
        similarities, is_determined, is_converged = self.refiner.refine(
            correspondences.source[np.newaxis],
            correspondences.target[np.newaxis],
            correspondences.information[np.newaxis],
            Similarities(
                np.array([initial.scale]),
                initial.rotation[np.newaxis],
                initial.translation[np.newaxis],
            ),
            constraints,
        )
        if not bool(is_determined.all()):
            raise ValueError(
                "the information of the pairs does not determine the transform"
            )
        if not bool(is_converged.all()):
            raise ValueError(
                f"Gauss-Newton did not converge in {self.max_iterations} steps"
            )
        return similarities.similarity(0)
