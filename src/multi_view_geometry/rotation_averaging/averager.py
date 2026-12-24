from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rotation import SpecialOrthogonalMatrix

from .parameters import RotationAveragingParameters
from .relative_rotations import RelativeRotations
from .result import RotationAveragingResult
from .tangent_refinement import TangentRefinement


@dataclass(frozen=True)
class GlobalRotationAverager:
    """
    Absolute camera rotations from relative ones, robust to outlier measurements.

    Multiple rotation averaging as in GLOMAP: an initialization (chordal
    relaxation or spanning tree), then L1 and robust iteratively reweighted least
    squares in the Lie algebra (Chatterjee and Govindu, 2018). Cameras without
    measurements get no rotation, and each connected component of the camera
    graph is solved in its own gauge.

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
        refinement = TangentRefinement(
            l1_iterations=parameters.l1_iterations,
            l1_scale=parameters.l1_scale,
            irls_iterations=parameters.irls_iterations,
            kernel=parameters.kernel,
            kernel_scale=parameters.kernel_scale,
            step_tolerance=parameters.step_tolerance,
            is_weighted=parameters.is_weighted,
            linear_solver=parameters.linear_solver,
        )
        progress = refinement.refine(relative, initializer.initialize(relative))
        residual_angles = (
            SpecialOrthogonalMatrix.angles(
                relative.residual_matrices(progress.rotations)
            )
            if len(relative.pairs)
            else np.zeros(0)
        )
        return RotationAveragingResult(
            rotations=progress.rotations,
            component_indices=relative.graph.component_indices,
            residual_angles=np.asarray(residual_angles, dtype=np.float64),
            l1_iterations=progress.l1_iterations,
            irls_iterations=progress.irls_iterations,
            is_converged=progress.is_converged,
        )
