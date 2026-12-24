from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from sample_consensus import ResidualCalculator

from ..pose_parameters import PoseParameters
from ..ray_angles import RayAngles


@dataclass(frozen=True)
class ReprojectionAngleResidualCalculator(ResidualCalculator):
    """
    Angle in radians between each observed ray and the ray toward its point.

    Points behind the camera get angles above pi / 2. Divide a pixel threshold by
    the focal length to compare.
    """

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """Return 2: the angle between two rays spans the tangent plane of the sphere."""
        return 2

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the angles with shape (K, N) for poses (K, 12) and rows (N, 6).
        """
        expected = PoseParameters.transformed(parameters, rows[:, 3:])
        return RayAngles.between(rows[:, :3], expected)
