from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from sample_consensus import ResidualCalculator

from ..ray_angles import RayAngles


@dataclass(frozen=True)
class TriangulationResidualCalculator(ResidualCalculator):
    """
    Angle in radians between each ray and the direction from its center to the point.

    Points behind a ray get angles above pi / 2. Divide a pixel threshold by the
    focal length to compare.
    """

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """Return 2: the angle between two rays spans the tangent plane of the sphere."""
        return 2

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the angles with shape (K, N) for points (K, 3) and rows (N, 6).
        """
        expected = parameters[:, None, :] - rows[:, :3]
        return RayAngles.between(rows[:, 3:], expected)
