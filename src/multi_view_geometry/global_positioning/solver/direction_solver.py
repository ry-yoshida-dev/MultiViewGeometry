from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ...linear_algebra import LinearAlgebra
from ...linear_systems import LinearSystemSolver
from ...robust import RobustKernel
from ..direction_graph import DirectionGraph
from .block_laplacian import BlockLaplacianSolver
from .direction_residual_function import DirectionResidualFunction
from .direction_solution import DirectionSolution
from .direction_step import DirectionStep
from .measurement_rejector import MeasurementRejector

INITIAL_TRUST_RADIUS = 1e4
"""Initial trust region radius, the inverse of the first damping; Ceres' default."""

MINIMUM_RELATIVE_DECREASE = 1e-3
"""Smallest ratio of actual to predicted decrease of an accepted step; Ceres' default."""

PARAMETER_TOLERANCE = 1e-8
"""Relative step size below which the solver stops; Ceres' default."""

_DIAGONAL_RANGE = (1e-6, 1e32)
"""Bounds of the damping diagonal, as in Ceres' Levenberg-Marquardt."""

MINIMUM_TRUST_RADIUS = 1.0 / _DIAGONAL_RANGE[1]
"""Trust region radius below which the solver stops; Ceres' default of 1e-32.

Ceres reports reaching it as convergence: near the minimum, rounding leaves no
step that lowers the cost, so every step is rejected until the radius
collapses."""


@dataclass(frozen=True)
class DirectionSolver:
    """
    Positions and scales minimizing robust direction residuals, by Levenberg-Marquardt.

    Minimizes ``Σ w_e ρ(|r_e|²) / 2`` over the positions of all nodes and the
    scale of every measurement, with the scales bounded below, the problem of
    GLOMAP's global positioning. Each step is a damped Gauss-Newton step of the
    residuals reweighted by ``ρ'``, iteratively reweighted least squares:
    Ceres, which GLOMAP uses, applies Triggs' correction with ``ρ''`` instead,
    which changes the path but not the stationary points. Each step eliminates
    the scales, scalar per measurement, and then the eliminated nodes, 3 x 3 per
    node, and solves the reduced system over the kept nodes, the Schur
    complement that Ceres' ``SPARSE_SCHUR`` solves. Scales on their bound that a
    step would push below it are held for that step, the active set of a
    projected Newton method, and the predicted decrease is that of the clipped
    step.

    The cost is bilinear in the scales and positions, so steps in the positions
    alone barely move along the valley where both change together. After every
    candidate step the free scales are therefore replaced by their optimal
    values for the new positions, in closed form, before the step is judged,
    except where the optimum lies on the bound, which would freeze the
    positions of a measurement pointing the wrong way: a variable projection
    (Golub and Pereyra, 1973) in its simplest form, exact for any monotone
    kernel, which can only lower the cost. Since every step starts at the
    optimal scales, the position part of the joint Gauss-Newton step is
    Kaufman's variable projection step (Kaufman, "A Variable Projection Method
    for Solving Separable Nonlinear Least Squares Problems", BIT 1975), by the
    result of Ruhe and Wedin ("Algorithms for Separable Nonlinear Least Squares
    Problems", SIAM Review 1980); it departs from it only by damping the
    scales too and by leaving scales whose optimum lies on the bound
    unprojected. The gain ratio compares the actual decrease, which includes
    the projection's, with the joint model's prediction, so it may exceed 1;
    the trust region is updated with the ratio capped at 1. On a ring of 500 cameras seen
    through tracks of four views, with a function tolerance of 1e-12, it
    converges in 63 steps, in a 27th of the time of the 2000 steps after which
    the plain iteration had not; with GLOMAP's tolerance the plain iteration stops after 71 steps
    far from the minimum, the projected one after 19 close to it.

    The positions of one kept node per connected component stay fixed, and for
    a scale-invariant residual so does the scale of one measurement per
    component: both are exact gauge choices that leave the cost unchanged.

    Parameters
    ----------
    residual : DirectionResidualFunction
        Form of the residuals.
    kernel : RobustKernel
        Robust kernel ρ.
    scale_lower_bound : float
        Smallest scale; steps are projected onto the bound.
    max_iterations : int
        Largest number of steps, accepted or not.
    function_tolerance : float
        Relative decrease of the cost below which the solver stops.
    gradient_tolerance : float
        Largest entry of the projected gradient below which the solver stops.
    is_scale_projected : bool
        Whether the free scales are set to their optimal values after every
        accepted step.
    linear_solver : LinearSystemSolver
        Solver of the reduced systems; an iterative one solves each step to its
        forcing tolerance, and the solution is not converged if a step's solve
        did not reach it.
    rejection : MeasurementRejector | None
        Measurements that leave the solve while they stay inconsistent with
        it; None keeps every measurement, as GLOMAP does.
    """

    residual: DirectionResidualFunction
    kernel: RobustKernel
    scale_lower_bound: float
    max_iterations: int
    function_tolerance: float
    gradient_tolerance: float
    is_scale_projected: bool
    linear_solver: LinearSystemSolver
    rejection: MeasurementRejector | None

    def solve(
        self, graph: DirectionGraph, positions: Float64Array, scales: Float64Array
    ) -> DirectionSolution:
        """
        Refine positions and scales from a start.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Initial positions of all nodes, (node_count, 3).
        scales : Float64Array
            Initial scales of all measurements, (E,), at least the lower bound.

        Returns
        -------
        DirectionSolution
            Positions, scales, cost, and how the solver stopped.

        Notes
        -----
        Measurements that leave the solve no longer count in the cost, and a
        node without measurements left is not positioned. The solution is
        converged when a tolerance stopped the solver on the measurements left, or
        a vanishing trust region, where rounding leaves no step that lowers the
        cost, rather than its iteration limit or an inexact linear solve; with outliers and without rejection this rarely
        happens within GLOMAP's 100 steps, since points keep sliding away (see
        :class:`MeasurementRejector`).
        """
        is_fixed_node = graph.fixed_nodes()
        is_active = graph.edges.degrees > 0
        is_fixed_scale = self.fixed_scales(graph)
        laplacian_solver = BlockLaplacianSolver.from_graph(graph, self.linear_solver)
        current_positions = positions.copy()
        current_scales = self._projected(
            graph, current_positions, scales, is_fixed_scale
        )
        weights = graph.weights.copy()
        is_used = np.ones(graph.count, dtype=np.bool_)
        inconsistent_steps = np.zeros(graph.count, dtype=np.int64)
        cost = self.cost(graph, current_positions, current_scales, weights)
        radius = INITIAL_TRUST_RADIUS
        decrease_factor = 2.0
        iterations = 0
        is_converged = graph.count == 0
        is_solved = True
        while iterations < self.max_iterations and not is_converged:
            step = self.step(
                laplacian_solver,
                current_positions,
                current_scales,
                1.0 / radius,
                is_fixed_node,
                is_fixed_scale,
                weights,
            )
            if step.gradient_norm <= self.gradient_tolerance:
                is_converged = True
                break
            iterations += 1
            is_solved = is_solved and step.is_solved
            candidate_positions = current_positions + step.positions
            candidate_scales = self._projected(
                graph,
                candidate_positions,
                current_scales + step.scales,
                is_fixed_scale,
            )
            candidate_cost = self.cost(
                graph, candidate_positions, candidate_scales, weights
            )
            actual = cost - candidate_cost
            predicted = step.predicted_decrease
            ratio = actual / predicted if predicted > 0.0 else -1.0
            if candidate_cost < cost and ratio > MINIMUM_RELATIVE_DECREASE:
                size = math.sqrt(
                    float(np.sum(step.positions**2))
                    + float(np.sum((candidate_scales - current_scales) ** 2))
                )
                active_positions = current_positions[is_active]
                # About their centroid: the distance from the origin, large for a
                # start in Earth-centred coordinates, says nothing of the steps.
                offsets = active_positions - np.mean(active_positions, axis=0)
                norm = math.sqrt(
                    float(np.sum(offsets**2)) + float(np.sum(current_scales**2))
                )
                current_positions = candidate_positions
                current_scales = candidate_scales
                previous = cost
                cost = candidate_cost
                # The projection adds to the decrease, so the ratio may exceed 1.
                quality = min(ratio, 1.0)
                radius /= max(1.0 / 3.0, 1.0 - (2.0 * quality - 1.0) ** 3)
                decrease_factor = 2.0
                is_converged = (
                    actual <= self.function_tolerance * previous
                    or size <= PARAMETER_TOLERANCE * (norm + PARAMETER_TOLERANCE)
                    or cost == 0.0
                )
                rejection = self.rejection
                if rejection is not None:
                    is_inconsistent = (
                        rejection.inconsistencies(graph, current_positions, is_used)
                        & is_used
                        & ~is_fixed_scale
                    )
                    inconsistent_steps = np.where(
                        is_inconsistent, inconsistent_steps + 1, 0
                    )
                    is_dropped = inconsistent_steps >= rejection.step_count
                    if np.any(is_dropped):
                        is_used &= ~is_dropped
                        inconsistent_steps[is_dropped] = 0
                        weights = np.where(is_used, graph.weights, 0.0)
                        moved = rejection.reset(graph, current_positions, is_used)
                        if moved is not current_positions:
                            current_positions = moved
                            current_scales = self._projected(
                                graph, current_positions, current_scales, is_fixed_scale
                            )
                        cost = self.cost(
                            graph, current_positions, current_scales, weights
                        )
                        is_converged = False
            else:
                radius /= decrease_factor
                decrease_factor *= 2.0
                if radius < MINIMUM_TRUST_RADIUS:
                    is_converged = True
                    break
        node_count = graph.node_count
        has_used = (
            np.bincount(graph.sources[is_used], minlength=node_count)
            + np.bincount(graph.targets[is_used], minlength=node_count)
        ) > 0
        current_positions[~(is_active & has_used)] = np.nan
        return DirectionSolution(
            positions=current_positions,
            scales=current_scales,
            is_used=is_used,
            cost=cost,
            iterations=iterations,
            is_converged=is_converged and is_solved,
        )

    def fixed_scales(self, graph: DirectionGraph) -> BoolArray:
        """
        Return whether each scale is held as the gauge, (E,).

        For a scale-invariant residual the first measurement of each connected
        component; none otherwise.
        """
        is_fixed_scale = np.zeros(graph.count, dtype=np.bool_)
        if self.residual.is_scale_invariant:
            is_fixed_scale[graph.component_first_measurements()] = True
        return is_fixed_scale

    def cost(
        self,
        graph: DirectionGraph,
        positions: Float64Array,
        scales: Float64Array,
        weights: Float64Array | None = None,
    ) -> float:
        """
        Return the robust cost ``Σ w ρ(|r|²) / 2`` of positions and scales.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Positions of all nodes, (node_count, 3).
        scales : Float64Array
            Scales of all measurements, (E,).
        weights : Float64Array | None, default None
            Weight of each measurement, (E,), zero for those left out; the
            graph's weights if None.
        """
        differences = positions[graph.targets] - positions[graph.sources]
        residuals = self.residual.residuals(graph.directions, differences, scales)
        squared = LinearAlgebra.dot(residuals, residuals)
        used_weights = graph.weights if weights is None else weights
        return 0.5 * float(np.sum(used_weights * self.kernel.costs(squared)))

    def step(
        self,
        laplacian_solver: BlockLaplacianSolver,
        positions: Float64Array,
        scales: Float64Array,
        damping: float,
        is_fixed_node: BoolArray,
        is_fixed_scale: BoolArray,
        weights: Float64Array | None = None,
    ) -> DirectionStep:
        """
        Return the damped step at positions and scales, with its predicted decrease.

        Parameters
        ----------
        laplacian_solver : BlockLaplacianSolver
            Solver of the reduced systems of the graph.
        positions : Float64Array
            Positions of all nodes, (node_count, 3).
        scales : Float64Array
            Scales of all measurements, (E,), at least the lower bound.
        damping : float
            Levenberg-Marquardt damping λ, the inverse trust region radius.
        is_fixed_node : BoolArray
            Whether each node's position is held, (node_count,).
        is_fixed_scale : BoolArray
            Whether each scale is held, (E,).
        weights : Float64Array | None, default None
            Weight of each measurement, (E,), zero for those left out; the
            graph's weights if None.
        """
        graph = laplacian_solver.graph
        sources, targets = graph.sources, graph.targets
        node_count = graph.node_count
        differences = positions[targets] - positions[sources]
        residuals = self.residual.residuals(graph.directions, differences, scales)
        squared = LinearAlgebra.dot(residuals, residuals)
        weights = (graph.weights if weights is None else weights) * self.kernel.weights(
            squared
        )
        scale_jacobians = self.residual.scale_jacobians(graph.directions, differences)
        factors = self.residual.position_factors(scales)
        # Normal equations per measurement: scale block h, its coupling c with x_b
        # (−c with x_a), position block w q² I, and the gradients of s and x_b.
        scale_hessians = weights * LinearAlgebra.dot(scale_jacobians, scale_jacobians)
        couplings = (-weights * factors)[:, np.newaxis] * scale_jacobians
        scale_gradients = weights * LinearAlgebra.dot(scale_jacobians, residuals)
        target_gradients = (-weights * factors)[:, np.newaxis] * residuals
        position_weights = weights * factors * factors
        node_diagonal = np.clip(
            np.bincount(sources, position_weights, node_count)
            + np.bincount(targets, position_weights, node_count),
            *_DIAGONAL_RANGE,
        )
        scale_diagonal = np.clip(scale_hessians, *_DIAGONAL_RANGE)
        damped = scale_hessians + damping * scale_diagonal
        is_blocked = (scales <= self.scale_lower_bound) & (scale_gradients > 0.0)
        inverse = np.where(is_fixed_scale | is_blocked, 0.0, 1.0 / damped)
        # Eliminating the scales leaves w q² I − c c^T / h between x_a and x_b.
        blocks = position_weights[:, np.newaxis, np.newaxis] * np.eye(3) - inverse[
            :, np.newaxis, np.newaxis
        ] * (couplings[:, :, np.newaxis] * couplings[:, np.newaxis, :])
        shifted = (inverse * scale_gradients)[:, np.newaxis] * couplings
        position_gradients = graph.scatter(target_gradients)
        gradients = graph.scatter(target_gradients - shifted)
        solution = laplacian_solver.solve(
            blocks, damping * node_diagonal, -gradients, is_fixed_node, is_inexact=True
        )
        position_steps = solution.values
        moves = position_steps[targets] - position_steps[sources]
        scale_steps = -inverse * (scale_gradients + LinearAlgebra.dot(couplings, moves))
        clipped = np.maximum(scales + scale_steps, self.scale_lower_bound) - scales
        # The decrease Σ w (|r|² − |r + J δ|²) / 2 of the reweighted linear model.
        linearized = (
            residuals
            + (-factors)[:, np.newaxis] * moves
            + clipped[:, np.newaxis] * scale_jacobians
        )
        predicted = 0.5 * float(
            np.sum(weights * (squared - LinearAlgebra.dot(linearized, linearized)))
        )
        free_gradients = position_gradients[~is_fixed_node]
        projected = np.where(
            is_fixed_scale,
            0.0,
            scales - np.maximum(scales - scale_gradients, self.scale_lower_bound),
        )
        gradient_norm = max(
            float(np.linalg.norm(free_gradients.ravel(), np.inf))
            if free_gradients.size
            else 0.0,
            float(np.linalg.norm(projected, np.inf)) if projected.size else 0.0,
        )
        return DirectionStep(
            position_steps, clipped, predicted, gradient_norm, solution.is_converged
        )

    def _projected(
        self,
        graph: DirectionGraph,
        positions: Float64Array,
        scales: Float64Array,
        is_fixed_scale: BoolArray,
    ) -> Float64Array:
        # The free scales replaced by their optimum for the positions where it
        # lies above the bound: on the bound the residual no longer depends on
        # the positions, which would then stay where they are.
        if not self.is_scale_projected:
            return scales.copy()
        differences = positions[graph.targets] - positions[graph.sources]
        optimal = self.residual.optimal_scales(
            graph.directions, differences, self.scale_lower_bound
        )
        is_replaced = ~is_fixed_scale & (optimal > self.scale_lower_bound)
        return np.where(is_replaced, optimal, scales)
