from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..direction_normalizer import DirectionNormalizer
from ..graph_edges import GraphEdges
from ..measurement_weight_validator import MeasurementWeightValidator


@dataclass(frozen=True, eq=False)
class RelativeDirections:
    """
    World-frame directions between camera centers, the input of translation averaging.

    For a relative pose ``(R_ij, t_ij)`` from camera i to camera j, the center of
    j seen from i points along ``−R_j^T t_ij`` in the world frame, given the
    absolute rotation ``R_j`` of camera j.

    Parameters
    ----------
    pairs : array_like
        Cameras (i, j) of each measurement, with shape (E, 2).
    directions : array_like
        Direction from ``c_i`` toward ``c_j`` of each measurement, with shape
        (E, 3), of any length.
    camera_count : int
        Number of cameras N.
    weights : array_like, optional
        Positive weight of each measurement, with shape (E,). Defaults to ones.

    Raises
    ------
    ValueError
        If the pairs are invalid (see :class:`GraphEdges`), a direction is zero or
        not finite, or the weights are not positive and finite.
    """

    pairs: IntegerArray
    directions: Float64Array
    camera_count: int
    weights: Float64Array | None = None

    def __post_init__(self) -> None:
        """Validate the measurements and store read-only copies."""
        graph = GraphEdges(np.asarray(self.pairs), self.camera_count)
        directions = (
            np.zeros((0, 3))
            if graph.count == 0 and np.size(self.directions) == 0
            else DirectionNormalizer.unit(self.directions, "directions", graph.count)
        )
        weights = MeasurementWeightValidator.validated(self.weights, graph.count)
        for array in (directions, weights):
            array.setflags(write=False)
        object.__setattr__(self, "pairs", graph.pairs)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "weights", weights)

    @property
    def count(self) -> int:
        """Return the number of measurements E."""
        return len(self.pairs)

    @property
    def direction_weights(self) -> Float64Array:
        """Return the weight of each measurement, ones when none were given, (E,)."""
        # Validation replaced None by ones.
        return cast(Float64Array, self.weights)

    def subset(self, is_kept: BoolArray) -> RelativeDirections:
        """
        Return the measurements selected by a mask, over the same cameras.

        Parameters
        ----------
        is_kept : BoolArray
            Whether to keep each measurement, (E,).

        Raises
        ------
        ValueError
            If the mask does not have shape (E,).
        """
        if is_kept.shape != (self.count,):
            raise ValueError(
                f"Invalid mask: must have shape ({self.count},), got shape {is_kept.shape}."
            )
        return RelativeDirections(
            self.pairs[is_kept],
            self.directions[is_kept],
            self.camera_count,
            self.direction_weights[is_kept],
        )
