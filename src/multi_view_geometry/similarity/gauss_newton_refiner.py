from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray

from .constraints import AlignmentConstraints
from .linearization import SimilarityLinearization
from .transforms import Similarities

_MAXIMUM_HALVINGS = 30
_EPSILON = float(np.finfo(np.float64).eps)
# Multiple of the typical decrement from rounding of the gradient within which a
# decrement cannot be told from rounding.
_ROUNDING_MARGIN = 16.0


@dataclass(frozen=True)
class GaussNewtonSimilarityRefiner:
    """
    Batched Gauss-Newton on the Mahalanobis cost of groups of point pairs.

    Each group minimizes ``Σ eᵢᵀ Ωᵢ eᵢ`` with ``eᵢ = s R xᵢ + t − yᵢ`` from its own
    start, linearized by `SimilarityLinearization` with the rotation updated on the
    manifold and the scale in logarithm. Points are centred on their
    information-weighted centroids first, so Earth-centred coordinates lose no
    precision. A group stops once converged, when its information leaves a direction
    free (see ``condition_limit``), or when no halving of its step lowers the cost.

    Convergence is judged by the Newton decrement ``λ² = gᵀ N⁻¹ g``, the squared
    length of the full step in the metric of the normal matrix ``N``, the inverse
    covariance of the fit: ``λ`` is the distance left to the optimum in standard
    deviations of the estimate, as far as the linearization holds, so the test is
    unit-free and, unlike a small change between steps, is not passed by a slow
    descent. A group has converged once ``λ ≤ decrement_tolerance``, or once ``λ²``
    is within a margin of the decrement that the rounding of the gradient alone
    would show, estimated from the operands of the residuals, which no further step
    can improve.

    A step is halved while it raises the cost, but a rise within the rounding of
    the cost is none: near the optimum the decrease predicted for a step falls below
    that rounding while the step still matters, and Gauss-Newton is trusted there.
    Where the cost cannot tell, a decrement that grows from one step to the next
    shows full steps overshooting, as they do when the residuals curve the cost more
    than the normal matrix does, so the steps of that group are halved from then on,
    which converges at any strict minimum. Over ten thousand random scenes of
    partial, anisotropic, flat, and Earth-centred targets every fit converged, with
    Accelerate and OpenBLAS alike, mostly within a few steps.

    Parameters
    ----------
    max_iterations : int, default 50
        Largest number of steps per group.
    decrement_tolerance : float, default 1e-6
        Largest Newton decrement, in standard deviations of the estimate, at which a
        group has converged.
    condition_limit : float, default 1e12
        Largest condition number of the Jacobi-equilibrated normal matrix for which
        the information of a group determines its transform.

    Raises
    ------
    ValueError
        If ``max_iterations`` is negative, ``decrement_tolerance`` is not positive,
        or ``condition_limit`` is not greater than 1.
    """

    max_iterations: int = 50
    decrement_tolerance: float = 1e-6
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_iterations < 0:
            raise ValueError(
                f"max_iterations must not be negative, got {self.max_iterations}"
            )
        if not self.decrement_tolerance > 0.0:
            raise ValueError(
                f"decrement_tolerance must be positive, got {self.decrement_tolerance}"
            )
        if not (np.isfinite(self.condition_limit) and self.condition_limit > 1.0):
            raise ValueError(
                f"condition_limit must be finite and greater than 1, got {self.condition_limit}"
            )

    def refine(
        self,
        source: Float64Array,
        target: Float64Array,
        information: Float64Array,
        similarities: Similarities,
        constraints: AlignmentConstraints,
    ) -> tuple[Similarities, BoolArray, BoolArray]:
        """
        Refine one transform per group of pairs, without validation.

        Parameters
        ----------
        source : Float64Array
            Source points, shape (B, M, 3).
        target : Float64Array
            Target points, shape (B, M, 3).
        information : Float64Array
            Information matrices of the targets, shape (B, M, 3, 3).
        similarities : Similarities
            Start of each group, B transforms.
        constraints : AlignmentConstraints
            Which parameters are free; the fixed ones keep the values of the starts.

        Returns
        -------
        tuple[Similarities, BoolArray, BoolArray]
            The refined transforms; whether the information of each group
            determines its transform at the last linearization, shape (B,); and
            whether it converged within ``max_iterations``, shape (B,). With zero
            iterations the starts are only judged.
        """
        weights = np.sum(np.diagonal(information, axis1=2, axis2=3), axis=2)
        total = np.sum(weights, axis=1, keepdims=True)
        normalized = weights / np.where(total > 0.0, total, 1.0)
        source_mean = np.sum(normalized[..., np.newaxis] * source, axis=1)
        target_mean = np.sum(normalized[..., np.newaxis] * target, axis=1)
        source = source - source_mean[:, np.newaxis]
        target = target - target_mean[:, np.newaxis]
        rotations = similarities.rotations.copy()
        scales = similarities.scales.copy()
        offsets = (
            similarities.apply_each(source_mean[:, np.newaxis])[:, 0] - target_mean
        )
        costs = self._costs(source, target, information, rotations, scales, offsets)
        count = len(scales)
        is_active = np.ones(count, dtype=np.bool_)
        is_determined = np.ones(count, dtype=np.bool_)
        is_converged = np.zeros(count, dtype=np.bool_)
        is_unverified = np.zeros(count, dtype=np.bool_)
        previous_decrements = np.full(count, np.inf)
        step_factors = np.ones(count)
        for iteration in range(self.max_iterations + 1):
            active = np.flatnonzero(is_active)
            if len(active) == 0:
                break
            linearization = SimilarityLinearization.at(
                source[active],
                target[active],
                information[active],
                rotations[active],
                scales[active],
                offsets[active],
                constraints,
            )
            gradients = linearization.gradient
            gradient_rounding, cost_rounding = self._rounding(
                linearization, target[active], offsets[active]
            )
            steps, noise, is_solvable = self._steps(
                linearization.normal, gradients, gradient_rounding
            )
            decrements = -np.sum(steps * gradients, axis=1)
            is_settled = is_solvable & (
                decrements
                <= np.maximum(self.decrement_tolerance**2, _ROUNDING_MARGIN * noise)
            )
            is_determined[active] = is_solvable
            is_converged[active] = is_settled
            if iteration == self.max_iterations:
                break
            # A decrement grown after a step the cost could not judge: overshooting.
            is_overshooting = is_unverified[active] & (
                decrements > previous_decrements[active]
            )
            step_factors[active[is_overshooting]] *= 0.5
            previous_decrements[active] = decrements
            is_accepted, is_unjudged = self._line_search(
                active[is_solvable],
                step_factors[active[is_solvable], np.newaxis] * steps[is_solvable],
                cost_rounding[is_solvable],
                source,
                target,
                information,
                rotations,
                scales,
                offsets,
                costs,
                constraints,
            )
            is_unverified[active[is_solvable]] = is_unjudged
            is_active[active] = False
            is_active[active[is_solvable][~is_settled[is_solvable] & is_accepted]] = (
                True
            )
        translations = (
            target_mean
            + offsets
            - scales[:, np.newaxis] * (rotations @ source_mean[..., np.newaxis])[..., 0]
        )
        return (
            Similarities(scales, rotations, translations),
            is_determined,
            is_converged,
        )

    def _steps(
        self, normals: Float64Array, gradients: Float64Array, rounding: Float64Array
    ) -> tuple[Float64Array, Float64Array, BoolArray]:
        """
        Solve the equilibrated normal equations of each group that is determined.

        Returns the steps, the decrement that rounding of the gradient alone would
        show, and whether each group is determined.
        """
        is_solvable = SimilarityLinearization.is_determined(
            normals, self.condition_limit
        )
        diagonals = np.diagonal(normals, axis1=1, axis2=2)
        scaling = 1.0 / np.sqrt(np.where(diagonals > 0.0, diagonals, 1.0))
        inverses = np.linalg.inv(
            np.where(
                is_solvable[:, np.newaxis, np.newaxis],
                scaling[:, :, np.newaxis] * normals * scaling[:, np.newaxis, :],
                np.eye(len(gradients.T), dtype=np.float64),
            )
        )
        steps = -scaling * (inverses @ (scaling * gradients)[..., np.newaxis])[..., 0]
        # Independent rounding errors add their variances along the inverse diagonal.
        noise = np.sum(
            np.diagonal(inverses, axis1=1, axis2=2) * (scaling * rounding) ** 2, axis=1
        )
        return np.where(is_solvable[:, np.newaxis], steps, 0.0), noise, is_solvable

    @staticmethod
    def _rounding(
        linearization: SimilarityLinearization,
        target: Float64Array,
        offsets: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Bound the rounding of each gradient component and of the cost of each group.

        Both follow from the rounding of the residuals, a machine epsilon of their
        operands, which dominates once the residuals are far smaller than the points.
        """
        residuals = linearization.residuals
        offsets = offsets[:, np.newaxis]
        residual_rounding = _EPSILON * (
            np.abs(residuals)
            + np.abs(residuals + target - offsets)
            + np.abs(offsets)
            + np.abs(target)
        )
        gradient_rounding = np.sum(
            np.abs(linearization.weighted_jacobians)
            @ residual_rounding[..., np.newaxis],
            axis=1,
        )[..., 0]
        weighted = np.abs(
            (linearization.information @ residuals[..., np.newaxis])[..., 0]
        )
        cost_rounding = 2.0 * np.sum(weighted * residual_rounding, axis=(1, 2))
        return gradient_rounding, cost_rounding

    def _line_search(
        self,
        groups: IndexArray,
        steps: Float64Array,
        cost_rounding: Float64Array,
        source: Float64Array,
        target: Float64Array,
        information: Float64Array,
        rotations: Float64Array,
        scales: Float64Array,
        offsets: Float64Array,
        costs: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[BoolArray, BoolArray]:
        """
        Halve each step until it does not raise the cost beyond rounding, in place.

        Returns whether each step was taken and whether its change of the cost was
        within the rounding of both costs.
        """
        is_accepted = np.zeros(len(groups), dtype=np.bool_)
        is_unverified = np.zeros(len(groups), dtype=np.bool_)
        steps = steps.copy()
        for _ in range(_MAXIMUM_HALVINGS):
            pending = np.flatnonzero(~is_accepted)
            if len(pending) == 0:
                break
            indices = groups[pending]
            candidate = SimilarityLinearization.updated(
                rotations[indices],
                scales[indices],
                offsets[indices],
                steps[pending],
                constraints,
            )
            candidate_costs = self._costs(
                source[indices], target[indices], information[indices], *candidate
            )
            is_lower = candidate_costs <= costs[indices] + 2.0 * cost_rounding[pending]
            lower = indices[is_lower]
            rotations[lower] = candidate[0][is_lower]
            scales[lower] = candidate[1][is_lower]
            offsets[lower] = candidate[2][is_lower]
            is_unverified[pending[is_lower]] = (
                candidate_costs[is_lower]
                > costs[lower] - 2.0 * cost_rounding[pending[is_lower]]
            )
            costs[lower] = candidate_costs[is_lower]
            is_accepted[pending[is_lower]] = True
            steps[pending[~is_lower]] *= 0.5
        return is_accepted, is_unverified

    @staticmethod
    def _costs(
        source: Float64Array,
        target: Float64Array,
        information: Float64Array,
        rotations: Float64Array,
        scales: Float64Array,
        offsets: Float64Array,
    ) -> Float64Array:
        """Return the sum of squared Mahalanobis distances of each group."""
        residuals = (
            scales[:, np.newaxis, np.newaxis] * (source @ np.swapaxes(rotations, 1, 2))
            + offsets[:, np.newaxis]
            - target
        )
        weighted = (information @ residuals[..., np.newaxis])[..., 0]
        return np.asarray(
            np.sum(np.sum(residuals * weighted, axis=2), axis=1), dtype=np.float64
        )
