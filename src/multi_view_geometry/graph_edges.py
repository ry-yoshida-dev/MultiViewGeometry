from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray
from scipy.sparse import csgraph


@dataclass(frozen=True, eq=False)
class GraphEdges:
    """
    Undirected edges between numbered nodes, such as the camera pairs of a view graph.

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
        pairs = GraphEdges.indices(self.pairs, "edges", self.node_count, 2)
        if np.any(np.equal(pairs[:, 0], pairs[:, 1])):
            raise ValueError("Invalid edges: must join two different nodes.")
        pairs.setflags(write=False)
        object.__setattr__(self, "pairs", pairs)

    @staticmethod
    def indices(
        values: npt.ArrayLike, name: str, bound: int, columns: int | None = None
    ) -> IntegerArray:
        """
        Return a validated int64 copy of indices in [0, bound).

        Parameters
        ----------
        values : array_like
            Indices with shape (E,), or (E, columns) when ``columns`` is given.
            An empty list is accepted for either shape.
        name : str
            Name used in error messages.
        bound : int
            Exclusive upper bound of the indices.
        columns : int, optional
            Required number of columns.

        Raises
        ------
        ValueError
            If the shape differs, a value is not an integer, or an index is out of
            range.
        """
        array = np.asarray(values)
        shape = (len(array),) if columns is None else (len(array), columns)
        if array.size == 0:
            return np.zeros(shape if array.ndim > 0 else (0,), dtype=np.int64)
        if array.shape != shape or array.ndim != (1 if columns is None else 2):
            expected = "(E,)" if columns is None else f"(E, {columns})"
            raise ValueError(
                f"Invalid {name}: must have shape {expected}, got shape {array.shape}."
            )
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers, got {array.dtype}.")
        indices = array.astype(np.int64, copy=True)
        if np.any(indices < 0) or np.any(indices >= bound):
            raise ValueError(f"Invalid {name}: must lie in [0, {bound}).")
        return indices

    @property
    def count(self) -> int:
        """Return the number of edges E."""
        return len(self.pairs)

    @property
    def degrees(self) -> IntegerArray:
        """Return the number of edges at each node, shape (N,)."""
        return np.bincount(self.pairs.ravel(), minlength=self.node_count)

    @property
    def component_indices(self) -> IntegerArray:
        """
        Return the connected component of each node, with shape (N,).

        Components are numbered 0, 1, ... in the order of their smallest node;
        nodes without edges get -1.
        """
        labels = np.full(self.node_count, -1, dtype=np.int64)
        if self.count == 0:
            return labels
        _, raw = csgraph.connected_components(self.adjacency(), directed=False)
        is_connected = self.degrees > 0
        # Renumber by first occurrence so that the numbering does not depend on scipy.
        _, first, inverse = np.unique(
            raw[is_connected], return_index=True, return_inverse=True
        )
        order = np.argsort(np.argsort(first))
        labels[is_connected] = order[inverse]
        return labels

    @property
    def component_roots(self) -> IntegerArray:
        """Return the smallest node of each connected component, shape (C,)."""
        labels = self.component_indices
        count = int(labels.max()) + 1 if labels.size else 0
        roots = np.full(count, self.node_count, dtype=np.int64)
        nodes = np.flatnonzero(labels >= 0)
        np.minimum.at(roots, labels[nodes], nodes)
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
