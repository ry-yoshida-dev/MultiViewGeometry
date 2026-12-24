from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra
from ..ray_depths import RayDepths
from .method import TriangulationMethod


class RayPairIntersection:
    """Closed-form triangulation of pairs of rays, by any triangulation method."""

    @staticmethod
    def points(
        first_centers: Float64Array,
        first_directions: Float64Array,
        second_centers: Float64Array,
        second_directions: Float64Array,
        method: TriangulationMethod,
    ) -> tuple[Float64Array, BoolArray]:
        """
        Triangulate pairs of rays broadcast over (..., 3).

        Parameters
        ----------
        first_centers, first_directions : Float64Array
            Centers and unit directions of the first rays, (..., 3).
        second_centers, second_directions : Float64Array
            Centers and unit directions of the second rays, (..., 3).
        method : TriangulationMethod
            The triangulation method.

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Points with shape (..., 3), and whether each lies in front of both
            rays and is determined, (...,).
        """
        match method:
            case TriangulationMethod.MIDPOINT | (
                TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT
            ):
                directions = (first_directions, second_directions)
            case TriangulationMethod.OPTIMAL_ANGULAR:
                directions = RayPairIntersection._coplanar(
                    second_centers - first_centers, first_directions, second_directions
                )
        first_depths, second_depths = RayDepths.closest(
            first_centers, directions[0], second_centers, directions[1]
        )
        first = first_centers + first_depths[..., np.newaxis] * directions[0]
        second = second_centers + second_depths[..., np.newaxis] * directions[1]
        is_front = np.greater(first_depths, 0.0) & np.greater(second_depths, 0.0)
        match method:
            case TriangulationMethod.INVERSE_DEPTH_WEIGHTED_MIDPOINT:
                with np.errstate(divide="ignore", invalid="ignore"):
                    share = first_depths / (first_depths + second_depths)
                points = first + share[..., np.newaxis] * (second - first)
            case TriangulationMethod.MIDPOINT | TriangulationMethod.OPTIMAL_ANGULAR:
                points = 0.5 * (first + second)
        is_valid = is_front & np.all(np.isfinite(points), axis=-1)
        return (points, is_valid)

    @staticmethod
    def _coplanar(
        baselines: Float64Array,
        first_directions: Float64Array,
        second_directions: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        # Rotate both rays by the least summed squared sines onto a plane containing
        # the baseline (Lee and Civera, 2019): the plane normal is the eigenvector of
        # the smaller eigenvalue of the Gram matrix of the rays projected along the
        # baseline, found as the baseline crossed with that of the larger one.
        with np.errstate(divide="ignore", invalid="ignore"):
            units = baselines / LinearAlgebra.norms(baselines)[..., np.newaxis]
        first = first_directions - (
            LinearAlgebra.dot(units, first_directions)[..., np.newaxis] * units
        )
        second = second_directions - (
            LinearAlgebra.dot(units, second_directions)[..., np.newaxis] * units
        )
        first_first = LinearAlgebra.dot(first, first)
        first_second = LinearAlgebra.dot(first, second)
        second_second = LinearAlgebra.dot(second, second)
        half_gap = 0.5 * (first_first - second_second)
        largest = 0.5 * (first_first + second_second) + np.hypot(half_gap, first_second)
        # Of the two equivalent eigenvector formulas the longer one is stable.
        is_first_form = np.greater_equal(first_first, second_second)
        alphas = np.where(is_first_form, largest - second_second, first_second)
        betas = np.where(is_first_form, first_second, largest - first_first)
        principal = alphas[..., np.newaxis] * first + betas[..., np.newaxis] * second
        normals = LinearAlgebra.cross(units, principal)
        with np.errstate(divide="ignore", invalid="ignore"):
            normals /= LinearAlgebra.norms(normals)[..., np.newaxis]
        return (
            first_directions
            - LinearAlgebra.dot(normals, first_directions)[..., np.newaxis] * normals,
            second_directions
            - LinearAlgebra.dot(normals, second_directions)[..., np.newaxis] * normals,
        )
