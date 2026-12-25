from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray

from ..graph_edges import GraphEdges


@dataclass(frozen=True, eq=False)
class DirectionGraph:
    """
    Unit directions between nodes whose positions are sought, split into kept and eliminated nodes.

    Nodes ``0 .. K − 1`` are kept, such as cameras, and the others are eliminated,
    such as points: every measurement starts at a kept node, so an eliminated
    node only meets kept ones and its 3 x 3 block can be eliminated from each
    step's normal equations in closed form.

    Parameters
    ----------
    kept_count : int
        Number of kept nodes K.
    node_count : int
        Number of nodes, kept and eliminated.
    sources : IntegerArray
        Kept node a of each measurement, with shape (E,).
    targets : IntegerArray
        Node b of each measurement, with shape (E,), different from its source.
    directions : Float64Array
        Unit direction from ``x_a`` toward ``x_b`` of each measurement, (E, 3).
    weights : Float64Array
        Positive weight of each measurement, (E,).

    Raises
    ------
    ValueError
        If the counts are inconsistent, a source is not kept, or a target is out
        of range or equal to its source.
    """

    kept_count: int
    node_count: int
    sources: IntegerArray
    targets: IntegerArray
    directions: Float64Array
    weights: Float64Array

    def __post_init__(self) -> None:
        """Validate the indices."""
        if not 0 <= self.kept_count <= self.node_count:
            raise ValueError(
                f"Invalid kept count: must lie in [0, {self.node_count}], got {self.kept_count}."
            )
        count = len(self.sources)
        if not (
            len(self.targets) == count
            and self.directions.shape == (count, 3)
            and self.weights.shape == (count,)
        ):
            raise ValueError("Invalid measurements: must have matching counts.")
        if count and (
            np.any(self.sources < 0)
            or np.any(self.sources >= self.kept_count)
            or np.any(self.targets < 0)
            or np.any(self.targets >= self.node_count)
            or np.any(np.equal(self.sources, self.targets))
        ):
            raise ValueError(
                "Invalid measurements: sources must be kept nodes and targets other nodes."
            )

    @property
    def count(self) -> int:
        """Return the number of measurements E."""
        return len(self.sources)

    @cached_property
    def edges(self) -> GraphEdges:
        """Return the measurements as undirected edges between the nodes, built once."""
        return GraphEdges(
            np.stack([self.sources, self.targets], axis=1), self.node_count
        )

    @cached_property
    def incidence(self) -> sparse.csr_array:
        """
        Return the signed incidence of the nodes and measurements, (node_count, E).

        Column e has +1 at the target and −1 at the source of measurement e, so
        that ``incidence @ values`` sums per node the values of the measurements
        ending there minus those starting there. Built once.
        """
        count = self.count
        return sparse.csr_array(
            (
                np.concatenate([np.ones(count), -np.ones(count)]),
                (
                    np.concatenate([self.targets, self.sources]),
                    np.concatenate([np.arange(count), np.arange(count)]),
                ),
            ),
            shape=(self.node_count, count),
        )

    def scatter(self, values: Float64Array) -> Float64Array:
        """
        Return per node the values of the measurements ending there minus those starting there.

        Parameters
        ----------
        values : Float64Array
            Values of the measurements with shape (E, ...).

        Returns
        -------
        Float64Array
            Sums with shape (node_count, ...).
        """
        width = int(np.prod(values.shape[1:]))
        flat = values.reshape(self.count, width)
        return np.asarray(self.incidence @ flat, dtype=np.float64).reshape(
            (self.node_count, *values.shape[1:])
        )

    @cached_property
    def endpoint_incidence(self) -> sparse.csr_array:
        """Return the unsigned incidence of the nodes and measurements, (node_count, E), built once."""
        return sparse.csr_array(abs(self.incidence))

    def accumulate(self, values: Float64Array) -> Float64Array:
        """
        Return per node the sum of the values of the measurements at either end.

        Parameters
        ----------
        values : Float64Array
            Values of the measurements with shape (E, ...).

        Returns
        -------
        Float64Array
            Sums with shape (node_count, ...).
        """
        width = int(np.prod(values.shape[1:]))
        flat = values.reshape(self.count, width)
        return np.asarray(self.endpoint_incidence @ flat, dtype=np.float64).reshape(
            (self.node_count, *values.shape[1:])
        )

    @property
    def is_eliminated(self) -> BoolArray:
        """Return whether the target of each measurement is an eliminated node, (E,)."""
        return self.targets >= self.kept_count

    def node_directions(self) -> tuple[IntegerArray, Float64Array]:
        """
        Return the nodes and directions of both ends of every measurement.

        Returns
        -------
        tuple[IntegerArray, Float64Array]
            Node of each end, (2E,), and the direction seen from it toward the
            other end, (2E, 3).
        """
        nodes = np.concatenate([self.sources, self.targets])
        directions = np.concatenate([self.directions, -self.directions])
        return (nodes, directions)

    def fixed_nodes(self) -> BoolArray:
        """
        Return the nodes whose positions a solve holds fixed, (node_count,).

        These are the nodes without measurements and the smallest node of each
        connected component, a kept node, which fixes the component's
        translation.
        """
        components = self.edges.component_indices
        is_active = components >= 0
        count = int(components.max()) + 1 if self.count else 0
        roots = np.full(count, self.node_count, dtype=np.int64)
        np.minimum.at(roots, components[is_active], np.flatnonzero(is_active))
        is_fixed = ~is_active
        is_fixed[roots] = True
        return is_fixed

    def component_first_measurements(self) -> IntegerArray:
        """Return the first measurement of each connected component, (C,)."""
        if self.count == 0:
            return np.zeros(0, dtype=np.int64)
        components = self.edges.component_indices[self.sources]
        _, first = np.unique(components, return_index=True)
        return first
