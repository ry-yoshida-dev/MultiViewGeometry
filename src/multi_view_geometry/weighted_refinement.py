from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import Float64Array, IntegerArray

from .refinable_model import RefinableModel

_MINIMUM_DAMPING = 1e-12
_MAXIMUM_DAMPING = 1e12


@dataclass(frozen=True)
class WeightedRefinement:
    """
    Fit a model to weighted rows, as sample consensus refinement requires.

    Starting models come from the minimal solver applied to well-spread samples of
    the most heavily weighted rows, plus any candidates the solver adds. The best
    of them is refined by Levenberg-Marquardt on the weighted squared residuals,
    with derivatives by central differences in local coordinates.

    Parameters
    ----------
    max_iterations : int, default 10
        Most Levenberg-Marquardt iterations. Zero returns the best start.
    sample_count : int, default 3
        Number of well-spread minimal samples that provide starting models.
    step : float, default 1e-6
        Step of the central differences in local coordinates.
    initial_damping : float, default 1e-3
        Starting Levenberg-Marquardt damping, relative to the diagonal.

    Raises
    ------
    ValueError
        If a count is negative, the sample count is zero, or the step or damping
        is not positive.
    """

    max_iterations: int = 10
    sample_count: int = 3
    step: float = 1e-6
    initial_damping: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_iterations < 0:
            raise ValueError(
                f"Invalid max iterations: must not be negative, got {self.max_iterations}."
            )
        if self.sample_count < 1:
            raise ValueError(
                f"Invalid sample count: must be at least 1, got {self.sample_count}."
            )
        for name, value in (("step", self.step), ("damping", self.initial_damping)):
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )

    def solve(
        self,
        model: RefinableModel,
        rows: Float64Array,
        weights: npt.ArrayLike,
        initial: Float64Array | None = None,
        candidates: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Fit one model to rows weighted by ``weights``.

        Parameters
        ----------
        model : RefinableModel
            The solver that defines the model.
        rows : Float64Array
            Data rows with shape (N, D).
        weights : array_like
            Non-negative weight of each row, with shape (N,).
        initial : Float64Array, optional
            Current estimate with shape (P,), such as the best model of sample
            consensus, to start from.
        candidates : Float64Array, optional
            Extra starting models with shape (K, P).

        Returns
        -------
        Float64Array | None
            Parameters with shape (P,), or None when fewer rows than a minimal
            sample have weight or no starting model exists.

        Raises
        ------
        ValueError
            If the weights do not have shape (N,) or are negative or not finite.
        """
        values = np.asarray(weights, dtype=np.float64)
        if values.shape != (len(rows),):
            raise ValueError(
                f"Invalid weights: must have shape ({len(rows)},), got shape {values.shape}."
            )
        if not np.all(np.isfinite(values)) or np.any(np.less(values, 0.0)):
            raise ValueError("Invalid weights: must be non-negative and finite.")
        is_used = np.greater(values, 0.0)
        if int(np.count_nonzero(is_used)) < model.sample_size:
            return None
        used_rows = rows[is_used]
        used_weights = values[is_used]
        samples = self._spread_samples(used_rows, used_weights, model.sample_size)
        starts = [model.solve_minimal(used_rows[samples])]
        if initial is not None:
            starts.append(initial[np.newaxis])
        if candidates is not None:
            starts.append(candidates)
        parameters = np.concatenate(starts)
        parameters = parameters[np.all(np.isfinite(parameters), axis=1)]
        if len(parameters) == 0:
            return None
        costs = self._costs(model, parameters, used_rows, used_weights)
        index = int(np.argmin(costs))
        best = parameters[index : index + 1].ravel()
        return self._refined(model, best, used_rows, used_weights)

    def _spread_samples(
        self, rows: Float64Array, weights: Float64Array, sample_size: int
    ) -> IntegerArray:
        # Greedy farthest-point selection in standardized row space, scaled by the
        # weights, from each of the most heavily weighted rows.
        scales = np.std(rows, axis=0)
        features = rows / np.where(np.greater(scales, 0.0), scales, 1.0)
        order = np.argsort(-weights, kind="stable")
        samples = np.empty((min(self.sample_count, len(rows)), sample_size), np.int64)
        starts = cast(list[int], order[: len(samples)].tolist())
        for sample, start in enumerate(starts):
            chosen = [start]
            distances = np.linalg.norm(features - features[start : start + 1], axis=1)
            for _ in range(sample_size - 1):
                scores = distances * weights
                scores[chosen] = -1.0
                index = int(np.argmax(scores))
                chosen.append(index)
                distances = np.minimum(
                    distances,
                    np.linalg.norm(features - features[index : index + 1], axis=1),
                )
            samples[sample] = chosen
        return samples

    @staticmethod
    def _costs(
        model: RefinableModel,
        parameters: Float64Array,
        rows: Float64Array,
        weights: Float64Array,
    ) -> Float64Array:
        residuals = model.refinement_residuals(parameters, rows)
        squared = np.sum(residuals * residuals, axis=-1)
        costs = squared @ weights
        return np.where(np.isfinite(costs), costs, np.inf)

    @staticmethod
    def _cost(
        model: RefinableModel,
        parameters: Float64Array,
        rows: Float64Array,
        weights: Float64Array,
    ) -> float:
        costs = WeightedRefinement._costs(model, parameters[np.newaxis], rows, weights)
        return math.fsum(cast(list[float], costs.tolist()))

    def _refined(
        self,
        model: RefinableModel,
        parameters: Float64Array,
        rows: Float64Array,
        weights: Float64Array,
    ) -> Float64Array:
        cost = self._cost(model, parameters, rows, weights)
        damping = self.initial_damping
        identity = np.eye(model.degrees_of_freedom)
        root_weights = np.sqrt(weights)[:, np.newaxis]
        for _ in range(self.max_iterations):
            steps = np.concatenate([identity, -identity]) * self.step
            shifted = model.refinement_residuals(model.retract(parameters, steps), rows)
            forward = shifted[: model.degrees_of_freedom]
            backward = shifted[model.degrees_of_freedom :]
            jacobian = (forward - backward) / (2.0 * self.step) * root_weights
            jacobian = np.moveaxis(jacobian, 0, -1).reshape(
                -1, model.degrees_of_freedom
            )
            residuals = model.refinement_residuals(parameters[np.newaxis], rows)
            whitened = (residuals * root_weights).ravel()
            if not (np.all(np.isfinite(jacobian)) and np.all(np.isfinite(whitened))):
                break
            normal = jacobian.T @ jacobian
            gradient = jacobian.T @ whitened
            diagonal = (normal + _MINIMUM_DAMPING) * identity
            is_accepted = False
            is_converged = False
            while damping <= _MAXIMUM_DAMPING:
                step = np.linalg.solve(normal + damping * diagonal, -gradient)
                candidate = model.retract(parameters, step[np.newaxis]).ravel()
                candidate_cost = self._cost(model, candidate, rows, weights)
                if candidate_cost < cost:
                    is_accepted = True
                    is_converged = cost - candidate_cost <= 1e-12 * cost
                    parameters, cost = candidate, candidate_cost
                    damping = max(damping / 10.0, _MINIMUM_DAMPING)
                    break
                damping *= 10.0
            if not is_accepted or is_converged:
                break
        return parameters
