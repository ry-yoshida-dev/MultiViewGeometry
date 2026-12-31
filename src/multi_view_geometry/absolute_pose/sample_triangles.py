from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array

from ..linear_algebra import LinearAlgebra

# Vertex pairs of the three sides, in the order (1, 2), (1, 3), (2, 3).
FIRST_VERTICES = [0, 0, 1]
SECOND_VERTICES = [1, 2, 2]


@dataclass(frozen=True, eq=False)
class SampleTriangles:
    """
    Minimal P3P samples as triangles of known points seen along three unit rays.

    Unknown depths ``l`` along the rays satisfy, for each side ``(i, j)``,
    ``l_i^2 + l_j^2 - 2 c_ij l_i l_j = a_ij``, or equivalently
    ``(l_i - l_j)^2 + s_ij l_i l_j = a_ij`` with the squared chord
    ``s_ij = |y_i - y_j|^2 = 2 (1 - c_ij)``, which keeps its precision for nearly
    parallel rays.

    Attributes
    ----------
    rays : Float64Array
        Unit rays with shape (B, 3, 3).
    points : Float64Array
        Points with shape (B, 3, 3).
    cosines : Float64Array
        Cosines ``c_ij`` of the angles between the rays of each side, (B, 3).
    chords : Float64Array
        Squared chords ``s_ij`` between the rays of each side, (B, 3).
    squared_sides : Float64Array
        Squared side lengths ``a_ij`` of the triangles, (B, 3).
    """

    rays: Float64Array
    points: Float64Array
    cosines: Float64Array
    chords: Float64Array
    squared_sides: Float64Array

    @classmethod
    def from_samples(cls, samples: Float64Array) -> SampleTriangles:
        """Build the triangles of samples (B, 3, 6) of rows ``[ray, point]``."""
        rays = samples[..., :3]
        points = samples[..., 3:]
        first_rays = rays[:, FIRST_VERTICES]
        second_rays = rays[:, SECOND_VERTICES]
        ray_differences = first_rays - second_rays
        sides = points[:, FIRST_VERTICES] - points[:, SECOND_VERTICES]
        return cls(
            rays=rays,
            points=points,
            cosines=LinearAlgebra.dot(first_rays, second_rays),
            chords=LinearAlgebra.dot(ray_differences, ray_differences),
            squared_sides=LinearAlgebra.dot(sides, sides),
        )
