from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray

from ..direction_graph import DirectionGraph


@dataclass(frozen=True, eq=False)
class SchurPattern:
    """
    Block sparsity of the reduced system over the kept nodes, computed once per problem.

    The reduced matrix has a 3 x 3 block on the diagonal of every kept node, at
    both orders of every measurement between kept nodes, and at both orders of
    every two measurements that share an eliminated node. The pattern sorts these
    contributions once, so that each step only sums their values.

    Parameters
    ----------
    kept_count : int
        Number of kept nodes K.
    kept_edges : IntegerArray
        Measurements between kept nodes, (Ek,).
    eliminated_edges : IntegerArray
        Measurements ending at eliminated nodes, sorted by that node, (Ee,).
    first_pairs : IntegerArray
        First of each pair of measurements sharing an eliminated node, as a
        position in ``eliminated_edges``, (Pe,), the pairs with ``first ≤ second``.
    second_pairs : IntegerArray
        Second of each pair, a position in ``eliminated_edges``, (Pe,).
    order : IntegerArray
        Order that groups the contributions by block, (C,).
    starts : IntegerArray
        Start of each block's run in that order, (B,).
    block_rows : IntegerArray
        Kept node of each block's rows, (B,), sorted with the columns.
    block_columns : IntegerArray
        Kept node of each block's columns, (B,).
    source_scatter : scipy.sparse.csr_array
        Sums values of the measurements in ``eliminated_edges`` into their
        sources, (K, Ee).
    target_scatter : scipy.sparse.csr_array
        Sums values of the measurements in ``eliminated_edges`` into their
        eliminated targets, numbered from 0, (node_count − K, Ee).
    """

    kept_count: int
    kept_edges: IntegerArray
    eliminated_edges: IntegerArray
    first_pairs: IntegerArray
    second_pairs: IntegerArray
    order: IntegerArray
    starts: IntegerArray
    block_rows: IntegerArray
    block_columns: IntegerArray
    source_scatter: sparse.csr_array
    target_scatter: sparse.csr_array

    @classmethod
    def from_graph(cls, graph: DirectionGraph) -> SchurPattern:
        """Create the pattern of a direction graph."""
        count = graph.kept_count
        is_eliminated = graph.is_eliminated
        kept_edges = np.flatnonzero(~is_eliminated)
        candidates = np.flatnonzero(is_eliminated)
        eliminated_edges = candidates[
            np.argsort(graph.targets[candidates], kind="stable")
        ]
        groups = graph.targets[eliminated_edges]
        size = len(groups)
        is_start = np.ones(size, dtype=np.bool_)
        is_start[1:] = groups[1:] != groups[:-1]
        group_starts = np.flatnonzero(is_start)
        group_ends = np.append(group_starts[1:], size)[: len(group_starts)]
        ends = np.repeat(group_ends, group_ends - group_starts)
        lengths = ends - np.arange(size)
        first_pairs = np.repeat(np.arange(size), lengths)
        offsets = np.arange(len(first_pairs)) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        second_pairs = first_pairs + offsets
        is_off = np.not_equal(first_pairs, second_pairs)
        sources = graph.sources
        diagonal = np.arange(count)
        kept_first = sources[kept_edges]
        kept_second = graph.targets[kept_edges]
        pair_first = sources[eliminated_edges[first_pairs]]
        pair_second = sources[eliminated_edges[second_pairs]]
        rows = np.concatenate(
            [diagonal, kept_first, kept_second, pair_first, pair_second[is_off]]
        )
        columns = np.concatenate(
            [diagonal, kept_second, kept_first, pair_second, pair_first[is_off]]
        )
        keys = rows * count + columns
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        is_block_start = np.ones(len(sorted_keys), dtype=np.bool_)
        is_block_start[1:] = sorted_keys[1:] != sorted_keys[:-1]
        starts = np.flatnonzero(is_block_start)
        block_keys = sorted_keys[starts]
        ones = np.ones(size)
        positions = np.arange(size)
        source_scatter = sparse.csr_array(
            (ones, (sources[eliminated_edges], positions)), shape=(count, size)
        )
        target_scatter = sparse.csr_array(
            (ones, (groups - count, positions)),
            shape=(graph.node_count - count, size),
        )
        return cls(
            kept_count=count,
            kept_edges=kept_edges,
            eliminated_edges=eliminated_edges,
            first_pairs=first_pairs,
            second_pairs=second_pairs,
            order=order,
            starts=starts,
            block_rows=block_keys // max(count, 1),
            block_columns=block_keys % max(count, 1),
            source_scatter=source_scatter,
            target_scatter=target_scatter,
        )

    @property
    def is_off_diagonal_pair(self) -> BoolArray:
        """Return whether each pair joins two different measurements, (Pe,)."""
        return np.not_equal(self.first_pairs, self.second_pairs)

    def assemble(
        self,
        diagonal_blocks: Float64Array,
        kept_blocks: Float64Array,
        pair_blocks: Float64Array,
        is_fixed: BoolArray,
    ) -> sparse.csr_array:
        """
        Sum the contributions into the reduced matrix with shape (3K, 3K).

        Parameters
        ----------
        diagonal_blocks : Float64Array
            Block of each kept node, (K, 3, 3).
        kept_blocks : Float64Array
            Block at (a, b) of each measurement between kept nodes, (Ek, 3, 3),
            symmetric; the same block goes to (b, a).
        pair_blocks : Float64Array
            Block at (a1, a2) of each pair, (Pe, 3, 3); its transpose goes to
            (a2, a1) for pairs of different measurements.
        is_fixed : BoolArray
            Whether each kept node is held fixed, (K,): its rows and columns are
            those of the identity.
        """
        values = np.concatenate(
            [
                diagonal_blocks,
                kept_blocks,
                kept_blocks,
                pair_blocks,
                np.swapaxes(pair_blocks[self.is_off_diagonal_pair], -1, -2),
            ]
        )
        blocks = np.add.reduceat(values[self.order], self.starts, axis=0)
        is_touching = is_fixed[self.block_rows] | is_fixed[self.block_columns]
        blocks[is_touching] = 0.0
        blocks[is_touching & (self.block_rows == self.block_columns)] = np.eye(3)
        count = self.kept_count
        pointers = np.zeros(count + 1, dtype=np.int64)
        _ = np.cumsum(np.bincount(self.block_rows, minlength=count), out=pointers[1:])
        return sparse.csr_array(
            sparse.bsr_array(
                (blocks, self.block_columns, pointers), shape=(3 * count, 3 * count)
            )
        )
