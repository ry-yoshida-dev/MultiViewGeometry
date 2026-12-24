from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...pose_parameters import PoseParameters
from ..essential_matrices import EssentialMatrices
from ..solver import RelativePoseSolver


@dataclass(frozen=True)
class EightPointRelativePoseSolver(RelativePoseSolver):
    """
    Linear relative pose from eight ray pairs (Longuet-Higgins, 1981).

    The null vector of the eight epipolar constraints is projected onto the
    essential matrices. One solution per sample makes it cheaper per hypothesis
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

        Samples whose pose would put a ray behind a camera are dropped.
        """
        poses = self.linear_poses(samples, np.ones(samples.shape[:-1]))
        is_front = EssentialMatrices.in_front(
            PoseParameters.rotations(poses),
            PoseParameters.translations(poses),
            samples[..., :3],
            samples[..., 3:],
        )
        return poses[np.all(np.equal(is_front, 1.0), axis=-1)]
