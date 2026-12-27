from __future__ import annotations

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra


class RigidBodyGrower:
    """
    Grows a rigid body by the nodes that two of its nodes fix.

    A node with directions to two nodes of a rigid body, at an angle of at
    least the minimum, is fixed relative to the body: its position is the
    intersection of two lines through known points. Adding such nodes until
    none is left grows a body over every triangle strip of a camera graph and,
    from a seed of two cameras and two points, over the cameras and points of a
    track graph. The adjacency is stored once; the scratch state is cleared
    after each growth.

    Parameters
    ----------
    node_count : int
        Number of nodes.
    sources, targets : IntegerArray
        Nodes of each direction, (E,).
    units : Float64Array
        Realized unit direction from source to target of each direction, (E, 3).
    minimum_sine : float
        Smallest sine of the angle between two directions at a node for them
        to fix it.
    """

    def __init__(
        self,
        node_count: int,
        sources: IntegerArray,
        targets: IntegerArray,
        units: Float64Array,
        minimum_sine: float,
    ) -> None:
        """Index the directions by node."""
        nodes = np.concatenate([sources, targets])
        order = np.argsort(nodes, kind="stable")
        self.offsets: IntegerArray = np.concatenate(
            [[0], np.cumsum(np.bincount(nodes, minlength=node_count))]
        ).astype(np.int64)
        self.neighbors: IntegerArray = np.concatenate([targets, sources])[order]
        count = len(sources)
        self.edges: IntegerArray = np.concatenate([np.arange(count), np.arange(count)])[
            order
        ]
        self.bearings: Float64Array = np.concatenate([units, -units])[order]
        self.minimum_sine: float = minimum_sine
        self._first: Float64Array = np.zeros((node_count, 3))
        self._has_first: BoolArray = np.zeros(node_count, dtype=np.bool_)
        self._best: Float64Array = np.zeros(node_count)
        self._touched: list[IntegerArray] = []

    def slots(self, nodes: IntegerArray) -> IntegerArray:
        """Return the positions in the adjacency of the directions at the nodes."""
        starts = self.offsets[nodes]
        counts = self.offsets[nodes + 1] - starts
        total = int(counts.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        shifts = np.repeat(starts - np.cumsum(counts) + counts, counts)
        return np.asarray(shifts + np.arange(total), dtype=np.int64)

    def step(self, is_member: BoolArray, frontier: IntegerArray) -> IntegerArray:
        """
        Add the nodes that the body fixes through the frontier, and return them.

        Parameters
        ----------
        is_member : BoolArray
            Whether each node is in the body, (node_count,); updated in place.
        frontier : IntegerArray
            Nodes added to the body since the last step.
        """
        slots = self.slots(frontier)
        neighbors = self.neighbors[slots]
        is_outside = ~is_member[neighbors]
        nodes = neighbors[is_outside]
        if len(nodes) == 0:
            return np.zeros(0, dtype=np.int64)
        bearings = self.bearings[slots][is_outside]
        is_new = ~self._has_first[nodes]
        if np.any(is_new):
            new, first = np.unique(nodes[is_new], return_index=True)
            self._first[new] = bearings[is_new][first]
            self._has_first[new] = True
            self._touched.append(new)
        sines = LinearAlgebra.norms(LinearAlgebra.cross(self._first[nodes], bearings))
        np.maximum.at(self._best, nodes, sines)
        candidates = np.unique(nodes)
        added = candidates[self._best[candidates] >= self.minimum_sine]
        is_member[added] = True
        return added

    def reset(self) -> None:
        """Clear the state of the last growth."""
        for touched in self._touched:
            self._has_first[touched] = False
            self._best[touched] = 0.0
        self._touched = []
