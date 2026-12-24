from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array


@dataclass(frozen=True, eq=False)
class TriangulatedPoints:
    """
    Points intersected from rays, with the quality of each intersection.

    Attributes
    ----------
    points : Float64Array
        Points with shape (M, 3), NaN where the rays do not determine one.
    triangulation_angles : Float64Array
        Largest angle in radians between two rays toward each point, (M,). Small
        angles mean poorly determined depths.
    is_valid : BoolArray
        Whether each point is determined and in front of all its rays, (M,).
    """

    points: Float64Array
    triangulation_angles: Float64Array
    is_valid: BoolArray
