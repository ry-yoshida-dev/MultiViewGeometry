from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rotation import SpecialOrthogonalAlgebra

from .parameters import RotationAveragingParameters
from .relative_rotations import RelativeRotations
from .result import RotationAveragingResult
from .tangent_space_refiner import TangentSpaceRotationRefiner


@dataclass(frozen=True)
class GlobalRotationAverager:
    """
    Absolute camera rotations from relative ones, robust to outlier measurements.

    Multiple rotation averaging as in GLOMAP: an initialization (chordal
    relaxation or spanning tree), then least absolute deviations and robust
    iteratively reweighted least squares in the Lie algebra (Chatterjee and
    Govindu, 2018). Cameras without measurements get no rotation, and each
    connected component of the camera graph is solved in its own gauge.

    GLOMAP averages twice, dropping the measurements whose residual exceeds 10
    degrees in between (glomap/controllers/global_mapper.cc); a caller does the
    same with :meth:`RotationAveragingResult.inlier_mask` and
    :meth:`RelativeRotations.subset`.

    Parameters
    ----------
    parameters : RotationAveragingParameters, default RotationAveragingParameters()
        Settings of the averaging.
    """

    parameters: RotationAveragingParameters = field(
        default_factory=RotationAveragingParameters
    )

    def average(self, relative: RelativeRotations) -> RotationAveragingResult:
        """
        Average the relative rotations into absolute ones.

        Parameters
        ----------
        relative : RelativeRotations
            Relative rotations ``R_ij = R_j R_i^T`` of camera pairs.

        Returns
        -------
        RotationAveragingResult
            Absolute rotations, components, and residual angles.
        """
        parameters = self.parameters
        initializer = parameters.initialization.build(
            parameters.is_weighted, parameters.linear_solver
        )
        refiner = TangentSpaceRotationRefiner(
            l1_iterations=parameters.l1_iterations,
            l1_solver=parameters.l1_solver,
            l1_step_tolerance=parameters.l1_step_tolerance,
            l1_cost_tolerance=parameters.l1_cost_tolerance,
            irls_iterations=parameters.irls_iterations,
            kernel=parameters.kernel,
            irls_step_tolerance=parameters.irls_step_tolerance,
            is_weighted=parameters.is_weighted,
            linear_solver=parameters.linear_solver,
        )
        refined = refiner.refine(relative, initializer.initialize(relative))
        residual_angles = (
            SpecialOrthogonalAlgebra.angles(
                relative.residual_matrices(refined.rotations)
            )
            if len(relative.pairs)
            else np.zeros(0)
        )
        return RotationAveragingResult(
            rotations=refined.rotations,
            component_indices=relative.graph.component_indices,
            residual_angles=np.asarray(residual_angles, dtype=np.float64),
            l1_iterations=refined.l1_iterations,
            l1_solver_iterations=refined.l1_solver_iterations,
            l1_costs=refined.l1_costs,
            irls_iterations=refined.irls_iterations,
            is_converged=refined.is_converged,
        )
