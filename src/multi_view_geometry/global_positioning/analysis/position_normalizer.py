from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra


class PositionNormalizer:
    """Fixes the similarity gauge of positions known up to translation and scale."""

    @staticmethod
    def normalized(
        centers: Float64Array,
        points: Float64Array,
        camera_components: IntegerArray,
        point_components: IntegerArray,
        is_reference: BoolArray,
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        """
        Return centers and points moved and scaled per component, with the scale factors.

        In each component the reference cameras get their centroid at the origin
        and a root-mean-square distance of 1 from it; components whose reference
        cameras coincide are only moved.

        Parameters
        ----------
        centers : Float64Array
            Camera centers with shape (N, 3).
        points : Float64Array
            Points with shape (P, 3).
        camera_components : IntegerArray
            Component of each camera, -1 for none, (N,).
        point_components : IntegerArray
            Component of each point, -1 for none, (P,).
        is_reference : BoolArray
            Whether each camera defines the gauge of its component, (N,).

        Returns
        -------
        tuple[Float64Array, Float64Array, Float64Array]
            The moved centers (N, 3) and points (P, 3), and the factor each
            component was scaled by, (C,).
        """
        count = (
            int(
                max(camera_components.max(initial=-1), point_components.max(initial=-1))
            )
            + 1
        )
        is_used = (
            is_reference
            & (camera_components >= 0)
            & np.all(np.isfinite(centers), axis=1)
        )
        labels = camera_components[is_used]
        weights = np.bincount(labels, minlength=count).astype(np.float64)
        sums = np.zeros((count, 3))
        np.add.at(sums, labels, centers[is_used])
        centroids = sums / np.maximum(weights, 1.0)[:, np.newaxis]
        offsets = centers[is_used] - centroids[labels]
        squared = LinearAlgebra.einsum("ij,ij->i", offsets, offsets)
        spreads: Float64Array = np.bincount(
            labels, squared, minlength=count
        ) / np.maximum(weights, 1.0)
        scales = np.where(
            spreads > 0.0, 1.0 / np.sqrt(np.where(spreads > 0.0, spreads, 1.0)), 1.0
        )
        moved_centers = centers.copy()
        is_camera = camera_components >= 0
        camera_labels = camera_components[is_camera]
        moved_centers[is_camera] = (
            centers[is_camera] - centroids[camera_labels]
        ) * scales[camera_labels, np.newaxis]
        moved_points = points.copy()
        is_point = point_components >= 0
        point_labels = point_components[is_point]
        moved_points[is_point] = (points[is_point] - centroids[point_labels]) * scales[
            point_labels, np.newaxis
        ]
        return (moved_centers, moved_points, scales)
