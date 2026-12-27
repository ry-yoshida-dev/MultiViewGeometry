from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import Float64Array, IntegerArray

from .derivative_method import DerivativeMethod
from .linearization import Linearization
from .refinable_model import RefinableModel

_MINIMUM_SCALE = 1e-12
_MAXIMUM_DAMPING = 1e16
_CONVERGENCE = 1e-12


@dataclass(frozen=True)
class WeightedModelRefiner:
    """
    Fit a model to weighted rows, as sample consensus refinement requires.

    Starting models are the current estimate when there is one, the candidates the
    solver adds, and the minimal solver applied to well-spread samples of the most
    heavily weighted rows. The best of them is refined by Levenberg-Marquardt on the
    weighted squared residuals in local coordinates of the model, with Marquardt's
    diagonal scaling and Nielsen's damping update. Each iteration evaluates the
    residuals and Jacobians once, at the trial step, and keeps them when the step is
    accepted.

    Parameters
    ----------
    max_iterations : int, default 10
        Most Levenberg-Marquardt iterations, accepted or not. Zero returns the best
        start.
    sample_count : int, default 3
        Number of well-spread minimal samples that provide starting models when no
        current estimate is given.
    warm_start_sample_count : int, default 1
        Number of well-spread minimal samples that compete with a given current
        estimate, as a fallback when the estimate has left the basin of the rows.
    derivative : DerivativeMethod, default DerivativeMethod.ANALYTIC
        How the Jacobians are obtained.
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
    warm_start_sample_count: int = 1
    derivative: DerivativeMethod = DerivativeMethod.ANALYTIC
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
        if self.warm_start_sample_count < 0:
            raise ValueError(
                "Invalid warm start sample count: must not be negative, got "
                + f"{self.warm_start_sample_count}."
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
        used_count = int(np.count_nonzero(is_used))
        if used_count < model.sample_size:
            return None
        if used_count < len(rows):
            rows = rows[is_used]
            values = values[is_used]
        starts: list[Float64Array] = []
        if initial is not None:
            starts.append(initial[np.newaxis])
        if candidates is not None:
            starts.append(candidates)
        sample_count = (
            self.sample_count if initial is None else self.warm_start_sample_count
        )
        if sample_count > 0:
            samples = self._spread_samples(
                rows, values, model.sample_size, min(sample_count, len(rows))
            )
            starts.append(model.solve_minimal(rows[samples]))
        parameters = np.concatenate(starts)
        parameters = parameters[np.all(np.isfinite(parameters), axis=1)]
        if len(parameters) == 0:
            return None
        best = cast(Float64Array, parameters[0])
        if len(parameters) > 1:
            residuals = model.refinement_residuals(parameters, rows)
            costs = np.sum(residuals * residuals, axis=-1) @ values
            index = int(np.argmin(np.where(np.isfinite(costs), costs, np.inf)))
            best = cast(Float64Array, parameters[index])
        return self._refined(model, best, rows, values)

    def linearization(
        self, model: RefinableModel, parameters: Float64Array, rows: Float64Array
    ) -> Linearization:
        """
        Return the residuals of one model (P,) and their Jacobians by this method.

        Parameters
        ----------
        model : RefinableModel
            The solver that defines the model.
        parameters : Float64Array
            Parameters of one model with shape (P,).
        rows : Float64Array
            Data rows with shape (N, D).

        Returns
        -------
        Linearization
            Residuals (N, C) and Jacobians (N, C, D).
        """
        match self.derivative:
            case DerivativeMethod.ANALYTIC:
                return model.linearize(parameters, rows)
            case DerivativeMethod.CENTRAL_DIFFERENCE:
                identity = np.eye(model.degrees_of_freedom) * self.step
                steps = np.concatenate([identity, -identity])
                shifted = model.refinement_residuals(
                    model.retract(parameters, steps), rows
                )
                forward = shifted[: model.degrees_of_freedom]
                backward = shifted[model.degrees_of_freedom :]
                jacobians = np.moveaxis((forward - backward) / (2.0 * self.step), 0, -1)
                residuals = cast(
                    Float64Array,
                    model.refinement_residuals(parameters[np.newaxis], rows)[0],
                )
                return Linearization(residuals=residuals, jacobians=jacobians)

    @staticmethod
    def _spread_samples(
        rows: Float64Array, weights: Float64Array, sample_size: int, count: int
    ) -> IntegerArray:
        # Greedy farthest-point selection in standardized row space, scaled by the
        # weights, from each of the most heavily weighted rows; all samples grow at
        # once, one row per step.
        scales = np.std(rows, axis=0)
        features = rows / np.where(np.greater(scales, 0.0), scales, 1.0)
        order = np.argsort(-weights, kind="stable")
        samples = np.empty((count, sample_size), dtype=np.int64)
        samples[:, 0] = order[:count]
        sample_indices = np.arange(count)
        distances = np.linalg.norm(features - features[samples[:, :1]], axis=-1)
        is_taken = np.zeros((count, len(rows)), dtype=np.bool_)
        is_taken[sample_indices, samples[:, 0]] = True
        for column in range(1, sample_size):
            scores = np.where(is_taken, -1.0, distances * weights)
            chosen = np.argmax(scores, axis=1)
            samples[:, column] = chosen
            is_taken[sample_indices, chosen] = True
            distances = np.minimum(
                distances,
                np.linalg.norm(features - features[chosen][:, np.newaxis], axis=-1),
            )
        return samples

    def _refined(
        self,
        model: RefinableModel,
        parameters: Float64Array,
        rows: Float64Array,
        weights: Float64Array,
    ) -> Float64Array:
        if self.max_iterations == 0:
            return parameters
        root_weights = np.sqrt(weights)
        current = self.linearization(model, parameters, rows)
        cost = self._cost(current, weights)
        if not np.isfinite(cost):
            return parameters
        dimension = model.degrees_of_freedom
        damping = self.initial_damping
        growth = 2.0
        for _ in range(self.max_iterations):
            jacobians = current.jacobians * root_weights[:, np.newaxis, np.newaxis]
            jacobians = jacobians.reshape(-1, dimension)
            whitened = (current.residuals * root_weights[:, np.newaxis]).ravel()
            normal = jacobians.T @ jacobians
            gradient = jacobians.T @ whitened
            if not (np.all(np.isfinite(normal)) and np.all(np.isfinite(gradient))):
                break
            scales = np.diagonal(normal) + _MINIMUM_SCALE
            step = np.linalg.solve(normal + np.diag(damping * scales), -gradient)
            # The decrease the linearized model predicts; none left means converged.
            predicted = -float(step @ (2.0 * gradient + normal @ step))
            if not predicted > _CONVERGENCE * cost:
                break
            candidate = cast(
                Float64Array, model.retract(parameters, step[np.newaxis])[0]
            )
            trial = self.linearization(model, candidate, rows)
            trial_cost = self._cost(trial, weights)
            if trial_cost < cost:
                ratio = (cost - trial_cost) / predicted
                is_converged = cost - trial_cost <= _CONVERGENCE * cost
                parameters, current, cost = candidate, trial, trial_cost
                damping *= max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                growth = 2.0
                if is_converged:
                    break
            else:
                damping *= growth
                growth *= 2.0
                if damping > _MAXIMUM_DAMPING:
                    break
        return parameters

    @staticmethod
    def _cost(linearization: Linearization, weights: Float64Array) -> float:
        residuals = linearization.residuals
        cost = float(np.sum(residuals * residuals, axis=-1) @ weights)
        return cost if np.isfinite(cost) else np.inf
