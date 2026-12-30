from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...pose_parameters import PoseParameters
from ..essential_matrix_algebra import EssentialMatrixAlgebra
from ..solver import RelativePoseSolver


@dataclass(frozen=True)
class EightPointRelativePoseSolver(RelativePoseSolver):
    """
    Linear relative pose from eight ray pairs (Longuet-Higgins, 1981).

    The null vector of the eight epipolar constraints, from a QR decomposition, is
    projected onto the essential matrices and split into poses by one singular
    value decomposition. One solution per sample makes it cheaper per hypothesis
    than the five-point method, but it degenerates when the points lie on a plane.
    """

    @property
    @override
    def sample_size(self) -> int:
        """Return 8."""
        return 8

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Solve each sample of eight rows (B, 8, 6) for its pose, returning (K, 12).

        Samples whose pose would put a ray behind a camera, or none in front of both,
        are dropped.
        """
        poses, fractions = self._linear_solutions(samples, np.ones(samples.shape[:-1]))
        is_behind = EssentialMatrixAlgebra.behind(
            PoseParameters.rotations(poses),
            PoseParameters.translations(poses),
            samples[..., :3],
            samples[..., 3:],
        )
        is_kept = np.greater(fractions, 0.0) & ~np.any(is_behind, axis=-1)
        return poses[is_kept]
