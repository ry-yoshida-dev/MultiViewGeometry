from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra
from ..linear_systems import LinearSystemSolver
from ..robust_kernel import RobustKernel
from .block_laplacian import BlockLaplacian
from .direction_graph import DirectionGraph
from .direction_residual import DirectionResidual
from .direction_solution import DirectionSolution

INITIAL_TRUST_RADIUS = 1e4
"""Initial trust region radius, the inverse of the first damping; Ceres' default."""

MINIMUM_RELATIVE_DECREASE = 1e-3
"""Smallest ratio of actual to predicted decrease of an accepted step; Ceres' default."""

PARAMETER_TOLERANCE = 1e-8
"""Relative step size below which the solver stops; Ceres' default."""

_DIAGONAL_RANGE = (1e-6, 1e32)
"""Bounds of the damping diagonal, as in Ceres' Levenberg-Marquardt."""


@dataclass(frozen=True)
class DirectionSolver:
    """
    Positions and scales minimizing robust direction residuals, by Levenberg-Marquardt.

    Minimizes ``Σ w_e ρ(|r_e|²) / 2`` over the positions of all nodes and the
    scale of every measurement, with the scales bounded below, as Ceres does for
    GLOMAP's global positioning. Each step eliminates the scales, scalar per
    measurement, and then the eliminated nodes, 3 x 3 per node, and solves the
    reduced system over the kept nodes, the Schur complement that Ceres'
    ``SPARSE_SCHUR`` solves. Scales on their bound that a step would push below
    it are held for that step, the active set of a projected Newton method.
    The positions of one kept node per connected
    component stay fixed, and for a scale-invariant residual so does the scale
    of one measurement per component: both are exact gauge choices that leave
    the cost unchanged. Robust kernels enter through their weights ``ρ'``.

    Parameters
    ----------
    residual : DirectionResidual
        Form of the residuals.
    kernel : RobustKernel
        Robust kernel ρ.
    kernel_scale : float
        Width of the kernel.
    scale_lower_bound : float
        Smallest scale; steps are projected onto the bound.
    max_iterations : int
        Largest number of steps, accepted or not.
    function_tolerance : float
        Relative decrease of the cost below which the solver stops.
    linear_solver : LinearSystemSolver
        Solver of the reduced systems; an iterative one solves each step to its
        forcing tolerance, and the solution is not converged if a step's solve
        did not reach it.
    """

    residual: DirectionResidual
    kernel: RobustKernel
    kernel_scale: float
    scale_lower_bound: float
    max_iterations: int
    function_tolerance: float
    linear_solver: LinearSystemSolver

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
        """
        is_fixed_node = graph.fixed_nodes()
        is_active = graph.edges.degrees > 0
        is_fixed_scale = np.zeros(graph.count, dtype=np.bool_)
        if self.residual.is_scale_invariant:
            is_fixed_scale[graph.component_first_measurements()] = True
        laplacian = BlockLaplacian.from_graph(graph, self.linear_solver)
        current_positions = positions.copy()
        current_scales = scales.copy()
        cost = self.cost(graph, current_positions, current_scales)
        radius = INITIAL_TRUST_RADIUS
        decrease_factor = 2.0
        iterations = 0
        is_converged = graph.count == 0
        is_solved = True
        while iterations < self.max_iterations and not is_converged:
            iterations += 1
            position_steps, scale_steps, predicted, is_step_solved = self._step(
                laplacian,
                current_positions,
                current_scales,
                1.0 / radius,
                is_fixed_node,
                is_fixed_scale,
            )
            is_solved = is_solved and is_step_solved
            candidate_positions = current_positions + position_steps
            candidate_scales = np.maximum(
                current_scales + scale_steps, self.scale_lower_bound
            )
            candidate_cost = self.cost(graph, candidate_positions, candidate_scales)
            actual = cost - candidate_cost
            ratio = actual / predicted if predicted > 0.0 else -1.0
            if candidate_cost < cost and ratio > MINIMUM_RELATIVE_DECREASE:
                size = math.sqrt(
                    float(np.sum(position_steps**2)) + float(np.sum(scale_steps**2))
                )
                norm = math.sqrt(
                    float(np.sum(current_positions[is_active] ** 2))
                    + float(np.sum(current_scales**2))
                )
                current_positions = candidate_positions
                current_scales = candidate_scales
                previous = cost
                cost = candidate_cost
                radius /= max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                decrease_factor = 2.0
                is_converged = (
                    actual <= self.function_tolerance * previous
                    or size <= PARAMETER_TOLERANCE * (norm + PARAMETER_TOLERANCE)
                    or cost == 0.0
                )
            else:
                radius /= decrease_factor
                decrease_factor *= 2.0
                if radius < 1.0 / _DIAGONAL_RANGE[1]:
                    break
        current_positions[~is_active] = np.nan
        return DirectionSolution(
            positions=current_positions,
            scales=current_scales,
            cost=cost,
            iterations=iterations,
            is_converged=is_converged and is_solved,
        )

    def cost(
        self, graph: DirectionGraph, positions: Float64Array, scales: Float64Array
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
        """
        differences = positions[graph.targets] - positions[graph.sources]
        residuals = self.residual.residuals(graph.directions, differences, scales)
        squared = LinearAlgebra.dot(residuals, residuals)
        return 0.5 * float(
            np.sum(graph.weights * self.kernel.costs(squared, self.kernel_scale))
        )

    def _step(
        self,
        laplacian: BlockLaplacian,
        positions: Float64Array,
        scales: Float64Array,
        damping: float,
        is_fixed_node: BoolArray,
        is_fixed_scale: BoolArray,
    ) -> tuple[Float64Array, Float64Array, float, bool]:
        # Return the position and scale steps and the decrease the model predicts.
        graph = laplacian.graph
        sources, targets = graph.sources, graph.targets
        node_count = graph.node_count
        differences = positions[targets] - positions[sources]
        residuals = self.residual.residuals(graph.directions, differences, scales)
        squared = LinearAlgebra.dot(residuals, residuals)
        weights = graph.weights * self.kernel.weights(squared, self.kernel_scale)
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
        original = np.zeros((node_count, 3))
        np.add.at(original, targets, target_gradients)
        np.subtract.at(original, sources, target_gradients)
        gradients = np.zeros((node_count, 3))
        np.add.at(gradients, targets, target_gradients - shifted)
        np.subtract.at(gradients, sources, target_gradients - shifted)
        solution = laplacian.solve(
            blocks, damping * node_diagonal, -gradients, is_fixed_node, is_inexact=True
        )
        position_steps = solution.values
        moves = position_steps[targets] - position_steps[sources]
        scale_steps = -inverse * (scale_gradients + LinearAlgebra.dot(couplings, moves))
        # The model decrease of the damped step: (−g·δ + λ δ^T D δ) / 2.
        predicted = 0.5 * (
            -float(np.sum(original * position_steps))
            - float(np.sum(scale_gradients * scale_steps))
            + damping
            * (
                float(np.sum(node_diagonal[:, np.newaxis] * position_steps**2))
                + float(np.sum(scale_diagonal * scale_steps**2))
            )
        )
        return (position_steps, scale_steps, predicted, solution.is_converged)
