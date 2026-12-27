from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from rotation import SpecialOrthogonalAlgebra

from ..graph_edges import GraphEdges
from ..measurement_weight_validator import MeasurementWeightValidator


@dataclass(frozen=True, eq=False)
class RelativeRotations:
    """
    Measured rotations between pairs of cameras, the input of rotation averaging.

    The absolute rotation ``R_i`` of camera i maps world directions into its frame,
    as in an absolute :class:`Pose`. The relative rotation of a pair (i, j) maps
    camera i's frame into camera j's, as in a relative :class:`Pose` from i to j:
    ``R_ij = R_j R_i^T``.

    Parameters
    ----------
    pairs : array_like
        Cameras (i, j) of each measurement, with shape (E, 2). Pairs may repeat.
    matrices : array_like
        Relative rotations ``R_ij`` with shape (E, 3, 3).
    camera_count : int
        Number of cameras N.
    weights : array_like, optional
        Positive confidence of each measurement, with shape (E,), such as its
        inlier count. Defaults to ones.

    Raises
    ------
    ValueError
        If the pairs are invalid (see :class:`GraphEdges`), the matrices do not
        have shape (E, 3, 3) or are not rotations within 1e-6, or the weights do
        not have shape (E,) or are not positive and finite.
    """

    pairs: IntegerArray
    matrices: Float64Array
    camera_count: int
    weights: Float64Array | None = None

    def __post_init__(self) -> None:
        """Validate the measurements and store read-only copies."""
        graph = GraphEdges(np.asarray(self.pairs), self.camera_count)
        count = graph.count
        matrices = np.array(self.matrices, dtype=np.float64, copy=True)
        if count == 0 and matrices.size == 0:
            matrices = np.zeros((0, 3, 3))
        if matrices.shape != (count, 3, 3):
            raise ValueError(
                f"Invalid matrices: must have shape ({count}, 3, 3), got shape {matrices.shape}."
            )
        if not np.all(np.isfinite(matrices)):
            raise ValueError("Invalid matrices: must be finite.")
        SpecialOrthogonalAlgebra.validate(matrices)
        weights = MeasurementWeightValidator.validated(self.weights, count)
        for array in (matrices, weights):
            array.setflags(write=False)
        object.__setattr__(self, "pairs", graph.pairs)
        object.__setattr__(self, "matrices", matrices)
        object.__setattr__(self, "weights", weights)

    @cached_property
    def graph(self) -> GraphEdges:
        """Return the camera pairs as a graph over the N cameras, built once."""
        return GraphEdges(self.pairs, self.camera_count)

    @property
    def edge_weights(self) -> Float64Array:
        """Return the weight of each measurement, ones when none were given, (E,)."""
        # Validation replaced None by ones.
        return cast(Float64Array, self.weights)

    def residual_matrices(self, rotations: Float64Array) -> Float64Array:
        """
        Return ``R_j^T R_ij R_i`` of each pair, the identity where consistent, (E, 3, 3).

        Parameters
        ----------
        rotations : Float64Array
            Absolute rotations ``R_i`` with shape (N, 3, 3).
        """
        first = rotations[self.pairs[:, 0]]
        second = rotations[self.pairs[:, 1]]
        return np.swapaxes(second, -1, -2) @ self.matrices @ first

    def subset(self, is_kept: BoolArray) -> RelativeRotations:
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
        if is_kept.shape != (len(self.pairs),):
            raise ValueError(
                f"Invalid mask: must have shape ({len(self.pairs)},), got shape {is_kept.shape}."
            )
        return RelativeRotations(
            self.pairs[is_kept],
            self.matrices[is_kept],
            self.camera_count,
            self.edge_weights[is_kept],
        )
