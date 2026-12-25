from __future__ import annotations

import numpy as np
from array_type import Float64Array, IntegerArray


class DirectionSpread:
    """Angular spread of the unit directions that meet at each node."""

    @staticmethod
    def angles(
        nodes: IntegerArray, directions: Float64Array, node_count: int
    ) -> Float64Array:
        """
        Return the spread angle in radians of the directions at each node, (node_count,).

        The spread is ``2 asin(√λ₂)`` for the middle eigenvalue λ₂ of the mean of
        ``v v^T``: the angle between them for two directions, and zero exactly
        when all directions at the node are parallel, so that the node can slide
        along their common line. Directions and their opposites count alike.
        Nodes without directions get zero.

        Parameters
        ----------
        nodes : IntegerArray
            Node of each direction, (D,).
        directions : Float64Array
            Unit directions with shape (D, 3).
        node_count : int
            Number of nodes.
        """
        outer = directions[:, :, np.newaxis] * directions[:, np.newaxis, :]
        sums = np.zeros((node_count, 3, 3))
        np.add.at(sums, nodes, outer)
        counts = np.bincount(nodes, minlength=node_count).astype(np.float64)
        means = sums / np.maximum(counts, 1.0)[:, np.newaxis, np.newaxis]
        middle = np.clip(np.linalg.eigvalsh(means)[:, 1], 0.0, 1.0)
        return 2.0 * np.arcsin(np.sqrt(middle))
