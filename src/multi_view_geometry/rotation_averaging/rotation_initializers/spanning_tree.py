from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray
from scipy.sparse import csgraph

from ..relative_rotations import RelativeRotations
from ..rotation_initializer import RotationInitializer


@dataclass(frozen=True)
class SpanningTreeRotationInitializer(RotationInitializer):
    """
    Chain the relative rotations along a maximum-weight spanning tree.

    Each component's tree is rooted at its smallest camera, and every other
    camera gets ``R_j = R_ij R_i`` from its parent i, which reproduces the
    measurements on the tree exactly and ignores all others. GLOMAP's
    initialization, with inlier counts as weights.
    """

    @override
    def initialize(self, relative: RelativeRotations) -> Float64Array:
        graph = relative.graph
        count = relative.camera_count
        rotations = np.full((count, 3, 3), np.nan)
        roots = graph.component_roots
        rotations[roots] = np.eye(3)
        if graph.count == 0:
            return rotations
        edges = self._best_edge_per_pair(relative)
        pairs = relative.pairs[edges]
        weights = relative.edge_weights[edges]
        # Positive costs, smallest for the heaviest edge: scipy drops zero entries.
        costs = weights.max() + 1.0 - weights
        tree = csgraph.minimum_spanning_tree(
            sparse.csr_array((costs, (pairs[:, 0], pairs[:, 1])), shape=(count, count))
        )
        keys = np.minimum(pairs[:, 0], pairs[:, 1]) * count + np.maximum(
            pairs[:, 0], pairs[:, 1]
        )
        symmetric = tree + tree.T
        root_list = cast(list[int], roots.tolist())
        for root in root_list:
            order, predecessors = csgraph.breadth_first_order(
                symmetric, root, directed=False
            )
            self._propagate(
                relative,
                rotations,
                symmetric,
                root,
                order,
                predecessors,
                edges,
                keys,
                count,
            )
        return rotations

    @staticmethod
    def _best_edge_per_pair(relative: RelativeRotations) -> IntegerArray:
        # The heaviest measurement of each unordered pair, ties to the first.
        pairs = relative.pairs
        count = relative.camera_count
        keys = np.minimum(pairs[:, 0], pairs[:, 1]) * count + np.maximum(
            pairs[:, 0], pairs[:, 1]
        )
        order = np.lexsort((np.arange(len(keys)), -relative.edge_weights, keys))
        is_first = np.ones(len(order), dtype=np.bool_)
        is_first[1:] = keys[order[1:]] != keys[order[:-1]]
        return order[is_first]

    @staticmethod
    def _propagate(
        relative: RelativeRotations,
        rotations: Float64Array,
        symmetric: sparse.csr_array,
        root: int,
        order: IntegerArray,
        predecessors: IntegerArray,
        edges: IntegerArray,
        keys: IntegerArray,
        count: int,
    ) -> None:
        children = order[1:]
        if len(children) == 0:
            return
        parents = predecessors[children]
        depths = csgraph.shortest_path(
            symmetric, directed=False, unweighted=True, indices=root
        )
        # The measurement of each tree edge, transposed when it points to the parent.
        sorted_keys = np.argsort(keys)
        child_keys = np.minimum(children, parents) * count + np.maximum(
            children, parents
        )
        edge_indices = edges[
            sorted_keys[np.searchsorted(keys[sorted_keys], child_keys)]
        ]
        matrices = relative.matrices[edge_indices]
        is_reversed = np.equal(relative.pairs[edge_indices, 0], children)
        matrices = np.where(
            is_reversed[:, np.newaxis, np.newaxis],
            np.swapaxes(matrices, -1, -2),
            matrices,
        )
        child_depths = np.asarray(depths, dtype=np.float64)[children].astype(np.int64)
        for depth in range(1, int(child_depths.max()) + 1):
            level = np.flatnonzero(np.equal(child_depths, depth))
            rotations[children[level]] = matrices[level] @ rotations[parents[level]]
