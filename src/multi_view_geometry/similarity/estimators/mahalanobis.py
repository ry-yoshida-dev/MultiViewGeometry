from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array

from ..constraints import AlignmentConstraints
from ..estimator import SimilarityEstimator
from ..linearization import SimilarityLinearization
from ..point_correspondences import PointCorrespondences
from ..transform import Similarity
from .closed_form import ClosedFormSimilarityEstimator

_MAXIMUM_HALVINGS = 30
# Relative cost increase accepted as rounding at convergence.
_COST_ROUNDING = 1e-15


@dataclass(frozen=True)
class MahalanobisSimilarityEstimator(SimilarityEstimator):
    """
    Maximum-likelihood alignment under the full covariance of every target.

    It minimizes the sum of squared Mahalanobis distances
    ``Σ eᵢᵀ Ωᵢ eᵢ`` with ``eᵢ = s R xᵢ + t − yᵢ``, the maximum-likelihood transform
    when each target is Gaussian with information ``Ωᵢ``: a GPS height half as
    accurate as its position, or a fix without height, pulls the solution only as
    much as it deserves. No closed form exists for anisotropic weights, so
    Gauss-Newton refines the closed-form solution with analytic Jacobians, the
    rotation updated on the manifold (``R ← exp(δ) R``) and the scale in logarithm
    (``s ← s·exp(σ)``) so it stays positive; points are centered first, so
    Earth-centred coordinates lose no precision. The start is the closed form, whose
    re-solves head for the same maximum likelihood, so any set of pairs whose
    information determines the transform can be solved, such as two full control
    points with several horizontal-only ones, or levelled heights without positions;
    Gauss-Newton finishes it to full precision in a few steps. A step that would
    raise the cost is halved, and iteration stops once the full step is below the
    tolerance. For isotropic information it returns the closed-form solution.

    The Levenberg-Marquardt of `WeightedRefinement` is not used: it fits
    scalar-weighted rows of sample consensus from several minimal-sample starts,
    while this fit has one start, already near the optimum; its damping regularizes
    a singular normal matrix silently, while this estimator must report that the
    information leaves a direction of the transform free; and it linearizes at the
    raw parameters, which loses precision for Earth-centred coordinates. The
    Gauss-Newton here shares `SimilarityLinearization` with the determinacy test of
    the closed form and the covariance of `AlignmentResult` instead.

    Parameters
    ----------
    initializer : ClosedFormSimilarityEstimator, default ClosedFormSimilarityEstimator()
        Closed-form solver of the starting transform.
    max_iterations : int, default 50
        Largest number of Gauss-Newton steps.
    step_tolerance : float, default 1e-12
        Convergence threshold on the rotation and log-scale steps, and on the
        translation step relative to the spread of the targets (or, for targets at
        one point, to their mean standard deviation), so it holds in any unit.
    condition_limit : float, default 1e12
        Largest condition number of the normal matrix after Jacobi equilibration,
        which removes the disparity of units between rotation, scale, and
        translation; above it the information does not determine the transform.

    Raises
    ------
    ValueError
        If ``max_iterations`` is negative, ``step_tolerance`` is not positive, or
        ``condition_limit`` is not greater than 1.
    """

    initializer: ClosedFormSimilarityEstimator = field(
        default_factory=ClosedFormSimilarityEstimator
    )
    max_iterations: int = 50
    step_tolerance: float = 1e-12
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_iterations < 0:
            raise ValueError(
                f"max_iterations must not be negative, got {self.max_iterations}"
            )
        if not self.step_tolerance > 0.0:
            raise ValueError(
                f"step_tolerance must be positive, got {self.step_tolerance}"
            )
        if not (np.isfinite(self.condition_limit) and self.condition_limit > 1.0):
            raise ValueError(
                f"condition_limit must be finite and greater than 1, got {self.condition_limit}"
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
            If there are too few pairs, they do not determine a transform, or their
            information leaves a direction of the transform undetermined.
        """
        initial = self.initializer.initial_transform(correspondences, constraints)
        weights = correspondences.weights / np.sum(correspondences.weights)
        measured = correspondences.weights > 0.0
        source_mean = weights @ correspondences.source
        target_mean = weights @ correspondences.target
        source = correspondences.source - source_mean
        target = correspondences.target - target_mean
        rotation = initial.rotation.copy()
        scale = initial.scale
        offset = initial.apply(source_mean) - target_mean
        target_size = float(np.sqrt(weights @ np.sum(target**2, axis=1)))
        if not target_size > 0.0:
            target_size = math.sqrt(
                float(np.mean(1.0 / correspondences.weights[measured]))
            )
        cost = self._cost(correspondences, source, target, rotation, scale, offset)
        for _ in range(self.max_iterations):
            linearization = SimilarityLinearization.at(
                source,
                target,
                correspondences.information,
                rotation,
                scale,
                offset,
                constraints,
            )
            step = self._gauss_newton_step(linearization)
            translation_step = float(np.linalg.norm(step[-3:], np.inf)) / target_size
            angle_step = (
                float(np.linalg.norm(step[:-3], np.inf)) if len(step) > 3 else 0.0
            )
            is_converged = max(translation_step, angle_step) < self.step_tolerance
            is_accepted = False
            for _ in range(_MAXIMUM_HALVINGS):
                candidate = SimilarityLinearization.updated(
                    rotation, scale, offset, step, constraints
                )
                candidate_cost = self._cost(correspondences, source, target, *candidate)
                if candidate_cost <= cost * (1.0 + _COST_ROUNDING):
                    rotation, scale, offset = candidate
                    cost = candidate_cost
                    is_accepted = True
                    break
                step = 0.5 * step
            if is_converged or not is_accepted:
                break
        translation = target_mean + offset - scale * (rotation @ source_mean)
        return Similarity(scale=scale, rotation=rotation, translation=translation)

    def _gauss_newton_step(
        self, linearization: SimilarityLinearization
    ) -> Float64Array:
        """Solve the equilibrated normal equations, checking their condition."""
        system = linearization.equilibrated_normal(self.condition_limit)
        if system is None:
            raise ValueError(
                "the information of the pairs does not determine the transform"
            )
        scaling, equilibrated = system
        return np.asarray(
            -scaling * np.linalg.solve(equilibrated, scaling * linearization.gradient),
            dtype=np.float64,
        )

    @staticmethod
    def _cost(
        correspondences: PointCorrespondences,
        source: Float64Array,
        target: Float64Array,
        rotation: Float64Array,
        scale: float,
        offset: Float64Array,
    ) -> float:
        """Return the sum of squared Mahalanobis distances."""
        residuals = scale * source @ rotation.T + offset - target
        return float(np.sum(correspondences.squared_mahalanobis(residuals)))
