from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray
from rotation import ExponentialMap

from ..linear_algebra import LinearAlgebra
from ..linear_systems import LinearSystemSolver
from ..robust_kernel import RobustKernel
from .refinement_progress import RefinementProgress
from .relative_rotations import RelativeRotations


@dataclass(frozen=True)
class TangentRefinement:
    """
    Robust rotation averaging in the Lie algebra by iteratively reweighted least squares.

    The method of Chatterjee and Govindu ("Robust Relative Rotation Averaging",
    TPAMI 2018) as GLOMAP runs it. Each step linearizes the residual
    ``φ_ij = log(R_j^T R_ij R_i)``, a rotation vector in the world frame, around
    the current rotations: updating ``R_i ← R_i exp(−δ_i)`` changes it to first
    order by ``δ_j − δ_i``, so a weighted least-squares step solves one scalar
    graph Laplacian over the cameras for three right-hand sides. The exact
    derivatives carry the inverse Jacobians of the exponential map, but
    ``J⁻¹(φ)^T φ = φ``, so the stationarity conditions ``Σ w_ij (±φ_ij) = 0``
    are those of the exact robust cost: the linearization only changes the path,
    not the solution. A first stage reweights by a smoothed L1 norm, which
    converges from a rough start; a second by a redescending kernel, which gives
    outliers no weight.

    Parameters
    ----------
    l1_iterations : int
        Largest number of L1 steps; 0 skips the stage.
    l1_scale : float
        Residual angle in radians below which the L1 stage is quadratic.
    irls_iterations : int
        Largest number of steps of the robust stage; 0 skips it.
    kernel : RobustKernel
        Kernel of the robust stage.
    kernel_scale : float
        Width of the robust kernel, a residual angle in radians.
    step_tolerance : float
        Mean rotation in radians of a step below which a stage stops.
    is_weighted : bool
        Whether the measurement weights scale the squared residuals.
    linear_solver : LinearSystemSolver
        Solver of the Laplacian systems.
    """

    l1_iterations: int
    l1_scale: float
    irls_iterations: int
    kernel: RobustKernel
    kernel_scale: float
    step_tolerance: float
    is_weighted: bool
    linear_solver: LinearSystemSolver

    def refine(
        self, relative: RelativeRotations, rotations: Float64Array
    ) -> RefinementProgress:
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
        RefinementProgress
            The refined rotations and the steps taken by each stage.
        """
        graph = relative.graph
        estimate = rotations.copy()
        is_free = graph.degrees > 0
        is_free[graph.component_roots] = False
        free = np.flatnonzero(is_free)
        if len(free) == 0 or graph.count == 0:
            return RefinementProgress(estimate, 0, 0, True)
        positions = np.full(relative.camera_count, -1, dtype=np.int64)
        positions[free] = np.arange(len(free))
        base = relative.edge_weights if self.is_weighted else np.ones(graph.count)
        stages = (
            (self.l1_iterations, RobustKernel.SOFT_L1, self.l1_scale),
            (self.irls_iterations, self.kernel, self.kernel_scale),
        )
        steps: list[int] = []
        is_converged = True
        for iterations, kernel, scale in stages:
            taken = 0
            is_stage_converged = iterations == 0
            for _ in range(iterations):
                residuals = np.negative(
                    ExponentialMap.from_matrices(relative.residual_matrices(estimate)),
                    dtype=np.float64,
                )
                squared = LinearAlgebra.dot(residuals, residuals)
                weights = base * kernel.weights(squared, scale)
                deltas = self._step(relative.pairs, positions, weights, residuals)
                update = np.zeros((relative.camera_count, 3))
                update[free] = deltas
                estimate[free] = estimate[free] @ ExponentialMap.to_matrices(-deltas)
                taken += 1
                mean_step = float(np.mean(ExponentialMap.angles(update[is_free])))
                if mean_step < self.step_tolerance:
                    is_stage_converged = True
                    break
            steps.append(taken)
            if iterations > 0:
                is_converged = is_stage_converged
        return RefinementProgress(estimate, steps[0], steps[1], is_converged)

    def _step(
        self,
        pairs: IntegerArray,
        positions: IntegerArray,
        weights: Float64Array,
        residuals: Float64Array,
    ) -> Float64Array:
        # Weighted least squares of δ_j − δ_i = r_ij over the free cameras: the
        # Laplacian Σ w (e_j − e_i)(e_j − e_i)^T and right side Σ w (e_j − e_i) r^T.
        first = positions[pairs[:, 0]]
        second = positions[pairs[:, 1]]
        size = int(positions.max()) + 1
        is_first_free = first >= 0
        is_second_free = second >= 0
        is_both = is_first_free & is_second_free
        diagonal = np.bincount(
            first[is_first_free], weights[is_first_free], size
        ) + np.bincount(second[is_second_free], weights[is_second_free], size)
        rows = np.concatenate([np.arange(size), first[is_both], second[is_both]])
        columns = np.concatenate([np.arange(size), second[is_both], first[is_both]])
        values = np.concatenate([diagonal, -weights[is_both], -weights[is_both]])
        laplacian = sparse.csr_array((values, (rows, columns)), shape=(size, size))
        weighted = weights[:, np.newaxis] * residuals
        right_hand_sides = np.zeros((size, 3))
        np.add.at(right_hand_sides, second[is_second_free], weighted[is_second_free])
        np.subtract.at(right_hand_sides, first[is_first_free], weighted[is_first_free])
        return self.linear_solver.solve(laplacian, right_hand_sides).values
