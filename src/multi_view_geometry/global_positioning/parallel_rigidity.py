from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpstrf

from ..linear_algebra import LinearAlgebra
from .direction_graph import DirectionGraph
from .schur_pattern import SchurPattern


@dataclass(frozen=True)
class ParallelRigidity:
    """
    The parallel rigid components of positioned nodes: groups whose directions fix their shape.

    Directions fix positions only up to motions that keep every measured
    difference parallel to itself. Besides translating and scaling the whole,
    such a motion, a flex, exists whenever the graph or the configuration is
    too weak, as for two rigid groups joined by a single direction, whose
    relative scale is then free, or cameras on a line seen only through each
    other. Parallel rigidity is a property of the graph and the configuration
    together (Kennedy, Daniilidis, Naroditsky, and Taylor, "Identifying Maximal
    Rigid Components in Bearing-Based Localization", IROS 2012; Theia's
    ``ExtractMaximallyParallelRigidSubgraph``).

    The test runs on the solved configuration, with the directions it
    realizes, so that every flex is an exact null vector of the matrix of the
    constraints ``(I − u u^T)(x_b − x_a) = 0``. The eliminated nodes, the
    points, are removed by their Schur complement; in each connected component
    the smallest kept node is fixed, and with it one neighbor along their
    direction, which removes translation and scale. A pivoted Cholesky
    factorization of the reduced matrix, Jacobi-scaled, reveals its rank and
    null space exactly to rounding: unlike the eigenvalues, which on a chain
    of n cameras fall as ``n⁻⁴`` and reach 1e-12 at 2000 cameras, its pivots
    stay of order one on rigid graphs. The kept nodes that no null vector moves
    form the rigid component of the fixed node; the rest is examined again on
    its own, until every kept node belongs to a component or a round limit is
    reached, after which every remaining kept node is a component of its own,
    as for cameras on a line, which only ever split into pairs.

    The reduced matrix is factorized densely, so the analysis is skipped above
    a number of kept nodes.

    Parameters
    ----------
    max_kept_count : int, default 2000
        Largest number of kept nodes analysed: the dense matrix of 2000 takes
        290 MB and its factorization about half a second.
    tolerance : float, default 1e-6
        Largest displacement of a node in a null vector of unit largest entry
        for it to count as unmoved.
    max_rounds : int, default 20
        Largest number of factorizations.

    Raises
    ------
    ValueError
        If the count is negative, the tolerance not in (0, 1), or the round
        limit not positive.
    """

    max_kept_count: int = 2000
    tolerance: float = 1e-6
    max_rounds: int = 20

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_kept_count < 0:
            raise ValueError(
                f"Invalid max_kept_count: must not be negative, got {self.max_kept_count}."
            )
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError(
                f"Invalid tolerance: must lie in (0, 1), got {self.tolerance}."
            )
        if self.max_rounds < 1:
            raise ValueError(
                f"Invalid max_rounds: must be positive, got {self.max_rounds}."
            )

    def is_analysed(self, graph: DirectionGraph) -> bool:
        """Whether the graph is small enough to be analysed."""
        return graph.kept_count <= self.max_kept_count

    def components(
        self, graph: DirectionGraph, positions: Float64Array
    ) -> IntegerArray:
        """
        Return the parallel rigid component of each kept node, (K,).

        Components are numbered 0, 1, ... in the order of their smallest node;
        kept nodes without measurements to positioned nodes get -1. A node alone
        in its component is not fixed by its directions. Graphs too large to be
        analysed get their connected components.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Solved positions of all nodes, (node_count, 3).
        """
        kept_count = graph.kept_count
        is_finite = np.all(np.isfinite(positions), axis=1)
        is_usable = is_finite[graph.sources] & is_finite[graph.targets]
        if not self.is_analysed(graph):
            return self._renumbered(
                self._subgraph(graph, is_usable).edges.component_indices[:kept_count]
            )
        labels = np.full(kept_count, -1, dtype=np.int64)
        is_remaining = np.zeros(kept_count, dtype=np.bool_)
        is_remaining[graph.sources[is_usable]] = True
        targets = graph.targets[is_usable]
        is_remaining[targets[targets < kept_count]] = True
        count = 0
        for _ in range(self.max_rounds):
            if not np.any(is_remaining):
                break
            is_kept_edge = is_usable & is_remaining[graph.sources]
            is_kept_edge &= (graph.targets >= kept_count) | is_remaining[
                np.minimum(graph.targets, kept_count - 1)
            ]
            subgraph = self._subgraph(graph, is_kept_edge)
            is_rigid = self._rigid_with_roots(subgraph, positions)
            is_alone = is_remaining & np.equal(subgraph.edges.degrees[:kept_count], 0)
            components = subgraph.edges.component_indices[:kept_count]
            is_assigned = is_remaining & is_rigid & ~is_alone
            assigned = np.unique(components[is_assigned])
            mapping = np.full(int(components.max(initial=-1)) + 1, -1, dtype=np.int64)
            mapping[assigned] = count + np.arange(len(assigned))
            labels[is_assigned] = mapping[components[is_assigned]]
            count += len(assigned)
            alone = np.flatnonzero(is_alone)
            labels[alone] = count + np.arange(len(alone))
            count += len(alone)
            is_remaining &= ~(is_assigned | is_alone)
        remaining = np.flatnonzero(is_remaining)
        labels[remaining] = count + np.arange(len(remaining))
        return self._renumbered(labels)

    @staticmethod
    def _subgraph(graph: DirectionGraph, is_kept_edge: BoolArray) -> DirectionGraph:
        return DirectionGraph(
            graph.kept_count,
            graph.node_count,
            graph.sources[is_kept_edge],
            graph.targets[is_kept_edge],
            graph.directions[is_kept_edge],
            graph.weights[is_kept_edge],
        )

    def _rigid_with_roots(
        self, graph: DirectionGraph, positions: Float64Array
    ) -> BoolArray:
        # The kept nodes that no flex moves relative to their component's root.
        kept_count = graph.kept_count
        if graph.count == 0:
            return np.zeros(kept_count, dtype=np.bool_)
        differences = positions[graph.targets] - positions[graph.sources]
        lengths = LinearAlgebra.norms(differences)
        is_long = lengths > 0.0
        units = differences / np.where(is_long, lengths, 1.0)[:, np.newaxis]
        blocks = np.where(
            is_long[:, np.newaxis, np.newaxis],
            np.eye(3) - units[:, :, np.newaxis] * units[:, np.newaxis, :],
            0.0,
        )
        is_fixed = graph.fixed_nodes()
        # A full block on one measurement at each root also fixes the scale.
        node_components = graph.edges.component_indices
        roots = np.flatnonzero(is_fixed & (node_components >= 0))
        root_of = np.full(len(roots), -1, dtype=np.int64)
        root_of[node_components[roots]] = roots
        edge_components = node_components[graph.sources]
        edge_roots = root_of[edge_components]
        candidates = np.flatnonzero(
            np.equal(graph.sources, edge_roots) | np.equal(graph.targets, edge_roots)
        )
        _, first = np.unique(edge_components[candidates], return_index=True)
        blocks[candidates[first]] = np.eye(3)
        matrix = self._reduced_matrix(graph, blocks, is_fixed[:kept_count])
        return ~self._moved(matrix)

    @staticmethod
    def _reduced_matrix(
        graph: DirectionGraph, blocks: Float64Array, is_fixed: BoolArray
    ) -> Float64Array:
        # The Schur complement over the kept nodes of the block Laplacian, with
        # pseudo-inverses for points whose rays are parallel.
        pattern = SchurPattern.from_graph(graph)
        kept_count = graph.kept_count
        diagonal = graph.accumulate(blocks)
        edges = pattern.eliminated_edges
        local = graph.targets[edges] - kept_count
        eliminated = diagonal[kept_count:]
        inverses = (
            np.asarray(np.linalg.pinv(eliminated, hermitian=True), dtype=np.float64)
            if len(eliminated)
            else np.zeros((0, 3, 3))
        )
        products = blocks[edges] @ inverses[local]
        pair_blocks = -(
            products[pattern.first_pairs] @ blocks[edges[pattern.second_pairs]]
        )
        return np.asarray(
            pattern.assemble(
                diagonal[:kept_count],
                -blocks[pattern.kept_edges],
                pair_blocks,
                is_fixed,
            ).toarray(),
            dtype=np.float64,
        )

    def _moved(self, matrix: Float64Array) -> BoolArray:
        # Whether each node moves in some null vector of the reduced matrix.
        size = len(matrix)
        scales = np.sqrt(np.maximum(np.diagonal(matrix), 0.0))
        scales = np.where(scales > 0.0, scales, 1.0)
        normalized = matrix / (scales[:, np.newaxis] * scales[np.newaxis, :])
        factor, pivots, rank, _ = dpstrf(normalized, lower=0, tol=-1.0)
        nodes = size // 3
        if rank >= size:
            return np.zeros(nodes, dtype=np.bool_)
        order = np.asarray(pivots, dtype=np.int64) - 1
        upper = np.triu(np.asarray(factor, dtype=np.float64))
        leading = upper[:rank, :rank]
        coupling = upper[:rank, rank:]
        null = np.zeros((size, size - rank))
        null[order[:rank]] = -np.asarray(
            solve_triangular(leading, coupling), dtype=np.float64
        )
        null[order[rank:]] = np.eye(size - rank)
        null /= scales[:, np.newaxis]
        null /= np.max(np.abs(null), axis=0, keepdims=True)
        displacements = np.max(np.abs(null), axis=1).reshape(nodes, 3).max(axis=1)
        return displacements > self.tolerance

    @staticmethod
    def _renumbered(labels: IntegerArray) -> IntegerArray:
        # Number the components in the order of their smallest node.
        result = np.full(len(labels), -1, dtype=np.int64)
        is_labelled = labels >= 0
        if not np.any(is_labelled):
            return result
        _, first, inverse = np.unique(
            labels[is_labelled], return_index=True, return_inverse=True
        )
        order = np.argsort(np.argsort(first))
        result[is_labelled] = order[inverse]
        return result
