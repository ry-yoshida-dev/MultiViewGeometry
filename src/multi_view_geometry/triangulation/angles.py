from __future__ import annotations

import numpy.typing as npt
from array_type import Float64Array

from ..direction_normalizer import DirectionNormalizer
from .ray_groups import RayGroups


class TriangulationAngles:
    """Triangulation angles of points from the directions of the rays toward them."""

    @staticmethod
    def largest(
        directions: npt.ArrayLike,
        point_indices: npt.ArrayLike,
        point_count: int | None = None,
    ) -> Float64Array:
        """
        Return the largest angle between two rays of each point, in radians.

        The angle depends only on the directions, so a point that is already known
        needs no triangulation: pass ``point - center`` for each of its views. It is
        the angle :class:`RayTriangulator` reports, computed the same way: through
        batched Gram matrices of each point's directions and the chord form of the
        widest pair, exact for small angles.

        Parameters
        ----------
        directions : array_like
            Ray directions of any length with shape (O, 3), such as the vectors from
            the camera centers to the points.
        point_indices : array_like
            Point of each ray, with shape (O,).
        point_count : int, optional
            Number of points M. Defaults to the largest index plus one.

        Returns
        -------
        Float64Array
            Angles with shape (M,), zero for points with fewer than two rays.

        Raises
        ------
        ValueError
            If the directions do not have shape (O, 3) or are zero or not finite, or
            the indices do not have shape (O,), are not non-negative integers, or
            reach the point count.
        """
        units = DirectionNormalizer.unit(directions, "directions")
        groups = RayGroups.from_point_indices(point_indices, len(units), point_count)
        return groups.largest_angles(units)
