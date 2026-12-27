from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray
from rotation import ExponentialMap

from ..least_absolute_deviations import L1Problem, L1Solution, L1Solver
from ..linear_algebra import LinearAlgebra
from ..linear_systems import LinearSystemSolver
from ..robust import RobustKernel
from .relative_rotations import RelativeRotations
from .tangent_refinement_result import TangentRefinementResult


@dataclass(frozen=True)
class TangentSpaceRotationRefiner:
    """
    Robust rotation averaging in the Lie algebra, by an L1 and a reweighted stage.

    The method of Chatterjee and Govindu ("Robust Relative Rotation Averaging",
    TPAMI 2018) as GLOMAP runs it. Each step linearizes the residual
    ``φ_ij = log(R_j^T R_ij R_i)``, a rotation vector in the world frame, around
    the current rotations: updating ``R_i ← R_i exp(−δ_i)`` changes it to first
    order by ``δ_j − δ_i``, so the step solves a regression over the incidence
    matrix of the camera graph for three right-hand sides. The exact derivatives
    carry the inverse Jacobians of the exponential map, but
    ``J⁻¹(φ)^T φ = φ``, so the stationarity conditions ``Σ w_ij (±φ_ij) = 0``
    are those of the exact robust cost: the linearization only changes the path,
    not the solution.

    The first stage solves each linearization as a least absolute deviations
    problem, ``min Σ |w (δ_j − δ_i − φ_ij)|`` over all entries, by the given L1
    solver, which converges from a rough start. The second reweights the
    residual norms by a redescending kernel, which gives outliers no weight,
    one weighted Laplacian solve per step.

    Parameters
    ----------
    l1_iterations : int
        Largest number of linearizations of the L1 stage; 0 skips the stage.
    l1_solver : L1Solver
        Solver of each linearization of the L1 stage.
    l1_step_tolerance : float
        Mean rotation in radians of a step below which the L1 stage stops.
    l1_cost_tolerance : float
        Relative decrease of the L1 cost over a linearization below which the
        L1 stage stops.
    irls_iterations : int
        Largest number of steps of the reweighted stage; 0 skips it.
    kernel : RobustKernel
        Kernel of the reweighted stage, of residual angles in radians.
    irls_step_tolerance : float
        Mean rotation in radians of a step below which the reweighted stage
        stops.
    is_weighted : bool
        Whether the measurement weights scale the residuals.
    linear_solver : LinearSystemSolver
        Solver of the Laplacian systems.
    """

    l1_iterations: int
    l1_solver: L1Solver
    l1_step_tolerance: float
    l1_cost_tolerance: float
    irls_iterations: int
    kernel: RobustKernel
    irls_step_tolerance: float
    is_weighted: bool
    linear_solver: LinearSystemSolver

    def refine(
        self, relative: RelativeRotations, rotations: Float64Array
    ) -> TangentRefinementResult:
        """
        Refine absolute rotations in place of a copy.

        Parameters
        ----------
        relative : RelativeRotations
            Relative rotations of the camera pairs.
        rotations : Float64Array
            Initial absolute rotations with shape (N, 3, 3), whose values at the
            smallest camera of each component stay fixed as the gauge.

        Returns
        -------
        TangentRefinementResult
            The refined rotations and the steps taken by each stage.
        """
        graph = relative.graph
        estimate = rotations.copy()
        is_free = graph.degrees > 0
        is_free[graph.component_roots] = False
        free = np.flatnonzero(is_free)
        if len(free) == 0 or graph.count == 0:
            return TangentRefinementResult(estimate, 0, 0, np.zeros(0), 0, True)
        incidence = self._incidence(relative.pairs, is_free)
        base = relative.edge_weights if self.is_weighted else np.ones(graph.count)
        l1_steps = 0
        l1_solver_iterations = 0
        l1_costs: list[float] = []
        is_l1_converged = self.l1_iterations == 0
        if self.l1_iterations > 0:
            problem = L1Problem(
                sparse.csr_array(sparse.diags_array(base) @ incidence),
                self.linear_solver,
            )
            solution: L1Solution | None = None
            targets = base[:, np.newaxis] * self._residuals(relative, estimate)
            l1_costs.append(self._l1_cost(targets))
            for round_index in range(self.l1_iterations):
                solution = self.l1_solver.solve(problem, targets, round_index, solution)
                l1_solver_iterations += solution.iterations
                l1_steps += 1
                step = self._step(estimate, is_free, solution.values)
                targets = base[:, np.newaxis] * self._residuals(relative, estimate)
                l1_costs.append(self._l1_cost(targets))
                if (
                    step < self.l1_step_tolerance
                    or l1_costs[-2] - l1_costs[-1]
                    <= self.l1_cost_tolerance * l1_costs[-2]
                ):
                    is_l1_converged = True
                    break
        irls_steps = 0
        is_irls_converged = self.irls_iterations == 0
        if self.irls_iterations > 0:
            transpose = sparse.csr_array(incidence.T)
            solver = self.linear_solver.prepared(
                sparse.csr_array(transpose @ incidence), 1
            )
            for _ in range(self.irls_iterations):
                residuals = self._residuals(relative, estimate)
                weights = base * self.kernel.weights(
                    LinearAlgebra.dot(residuals, residuals)
                )
                laplacian = sparse.csr_array(
                    transpose @ sparse.diags_array(weights) @ incidence
                )
                right_hand_sides = np.asarray(
                    transpose @ (weights[:, np.newaxis] * residuals), dtype=np.float64
                )
                deltas = solver.solve(laplacian, right_hand_sides).values
                irls_steps += 1
                if self._step(estimate, is_free, deltas) < self.irls_step_tolerance:
                    is_irls_converged = True
                    break
        return TangentRefinementResult(
            estimate,
            l1_steps,
            l1_solver_iterations,
            np.array(l1_costs),
            irls_steps,
            is_irls_converged if self.irls_iterations > 0 else is_l1_converged,
        )

    @staticmethod
    def _incidence(pairs: IntegerArray, is_free: BoolArray) -> sparse.csr_array:
        # Rows e_j − e_i of the pairs (i, j) over the free cameras.
        positions = np.full(len(is_free), -1, dtype=np.int64)
        free_count = int(np.count_nonzero(is_free))
        positions[is_free] = np.arange(free_count)
        columns = positions[pairs].ravel()
        rows = np.repeat(np.arange(len(pairs)), 2)
        values = np.tile(np.array([-1.0, 1.0]), len(pairs))
        is_kept = columns >= 0
        return sparse.csr_array(
            (values[is_kept], (rows[is_kept], columns[is_kept])),
            shape=(len(pairs), free_count),
        )

    @staticmethod
    def _residuals(
        relative: RelativeRotations, rotations: Float64Array
    ) -> Float64Array:
        # −log(R_j^T R_ij R_i): the step δ_j − δ_i that would cancel each residual.
        return np.negative(
            ExponentialMap.from_matrices(relative.residual_matrices(rotations)),
            dtype=np.float64,
        )

    @staticmethod
    def _l1_cost(targets: Float64Array) -> float:
        # Σ |w φ| over all entries.
        magnitudes: Float64Array = np.abs(targets)
        return float(magnitudes.sum())

    @staticmethod
    def _step(
        rotations: Float64Array, is_free: BoolArray, deltas: Float64Array
    ) -> float:
        # Apply R_i ← R_i exp(−δ_i) and return the mean rotation of the step.
        rotations[is_free] = rotations[is_free] @ ExponentialMap.to_matrices(-deltas)
        return float(np.mean(ExponentialMap.angles(deltas)))
