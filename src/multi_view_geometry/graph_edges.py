from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray
from scipy.sparse import csgraph

from .measurement_index_validator import MeasurementIndexValidator


@dataclass(frozen=True, eq=False)
class GraphEdges:
    """
    Undirected edges between numbered nodes, such as the camera pairs of a view graph.

    The degrees and components are computed once, on first use.

    Parameters
    ----------
    pairs : array_like
        Node indices of each edge, with shape (E, 2). Edges may repeat.
    node_count : int
        Number of nodes N; indices lie in [0, N).

    Raises
    ------
    ValueError
        If the pairs do not have shape (E, 2), are not integers in [0, N), or join
        a node to itself, or if the node count is negative.
    """

    pairs: IntegerArray
    node_count: int

    def __post_init__(self) -> None:
        """Validate the edges and store a read-only int64 copy."""
        if self.node_count < 0:
            raise ValueError(
                f"Invalid node count: must not be negative, got {self.node_count}."
            )
        pairs = MeasurementIndexValidator.validated(
            self.pairs, "edges", self.node_count, 2
        )
        if np.any(np.equal(pairs[:, 0], pairs[:, 1])):
            raise ValueError("Invalid edges: must join two different nodes.")
        pairs.setflags(write=False)
        object.__setattr__(self, "pairs", pairs)

    @property
    def count(self) -> int:
        """Return the number of edges E."""
        return len(self.pairs)

    @cached_property
    def degrees(self) -> IntegerArray:
        """Return the number of edges at each node, read-only, shape (N,)."""
        degrees = np.bincount(self.pairs.ravel(), minlength=self.node_count)
        degrees.setflags(write=False)
        return degrees

    @cached_property
    def component_indices(self) -> IntegerArray:
        """
        Return the connected component of each node, read-only, with shape (N,).

        Components are numbered 0, 1, ... in the order of their smallest node;
        nodes without edges get -1.
        """
        labels = np.full(self.node_count, -1, dtype=np.int64)
        if self.count == 0:
            labels.setflags(write=False)
            return labels
        _, raw = csgraph.connected_components(self.adjacency(), directed=False)
        is_connected = self.degrees > 0
        # Renumber by first occurrence so that the numbering does not depend on scipy.
        _, first, inverse = np.unique(
            raw[is_connected], return_index=True, return_inverse=True
        )
        order = np.argsort(np.argsort(first))
        labels[is_connected] = order[inverse]
        labels.setflags(write=False)
        return labels

    @cached_property
    def component_roots(self) -> IntegerArray:
        """Return the smallest node of each connected component, read-only, shape (C,)."""
        labels = self.component_indices
        count = int(labels.max()) + 1 if labels.size else 0
        roots = np.full(count, self.node_count, dtype=np.int64)
        nodes = np.flatnonzero(labels >= 0)
        np.minimum.at(roots, labels[nodes], nodes)
        roots.setflags(write=False)
        return roots

    def adjacency(self, weights: Float64Array | None = None) -> sparse.csr_array:
        """
        Return the symmetric adjacency matrix with shape (N, N).

        Parameters
        ----------
        weights : Float64Array, optional
            Weight of each edge, (E,); repeated edges add up. Defaults to ones.
        """
        values = np.ones(self.count) if weights is None else weights
        rows = np.concatenate([self.pairs[:, 0], self.pairs[:, 1]])
        columns = np.concatenate([self.pairs[:, 1], self.pairs[:, 0]])
        return sparse.csr_array(
            (np.concatenate([values, values]), (rows, columns)),
            shape=(self.node_count, self.node_count),
        )
