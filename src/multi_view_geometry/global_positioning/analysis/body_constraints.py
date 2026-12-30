from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra
from .rigid_bodies import RigidBodies

# Squared angle in radians between the rays of a point below which they are parallel.
_PARALLEL_TOLERANCE = 1e-14
# Largest number of 3 x 4 blocks of free points reduced at once, about 100 MB.
_BLOCK_LIMIT = 500_000
# Multiplications a dense product makes at least in the time of one of a sparse product.
_DENSE_SPEEDUP = 40.0


@dataclass(frozen=True)
class BodyConstraints:
    """
    The directions left between rigid bodies, in the motions of the bodies.

    Each body moves by a translation and a scale, four unknowns, as
    ``x = t + s q`` for the position ``q`` of each of its nodes relative to its
    centroid and radius; each node in no body, a free node, moves by a
    translation. A direction between two groups constrains their motions by
    ``u × (x_b − x_a) = 0``, and a node in two bodies ties their motions
    at it by ``x_b − x_a = 0``. Free points, the eliminated nodes in no body,
    are removed by their Schur complement when the matrix is assembled.

    Groups are the bodies ``0 .. B − 1`` followed by the free kept nodes.

    Parameters
    ----------
    body_sizes : IntegerArray
        Number of nodes of each body, (B,).
    free_nodes : IntegerArray
        Node of each free kept node's group, (F,).
    node_groups : IntegerArray
        Group of each node, its largest body for a node in several, -1 for free
        points and unused nodes, (node_count,).
    point_count : int
        Number of free points.
    weights : Float64Array
        Matrix of each constraint, (R, 3, 3): the cross product with its direction,
        or the identity for ties.
    units : Float64Array
        Realized unit direction of each constraint, zero for ties, (R, 3).
    term_rows : IntegerArray
        Constraint of each term, (T,); each constraint has two terms.
    term_signs : Float64Array
        Sign of each term, (T,).
    term_groups : IntegerArray
        Group of each term, -1 for a free point, (T,).
    term_points : IntegerArray
        Free point of each term, -1 for a group, (T,).
    term_offsets : Float64Array
        Position ``q`` of each body term's node in its body, zero for the
        others, (T, 3).
    """

    body_sizes: IntegerArray
    free_nodes: IntegerArray
    node_groups: IntegerArray
    point_count: int
    weights: Float64Array
    units: Float64Array
    term_rows: IntegerArray
    term_signs: Float64Array
    term_groups: IntegerArray
    term_points: IntegerArray
    term_offsets: Float64Array

    @classmethod
    def from_bodies(
        cls,
        bodies: RigidBodies,
        positions: Float64Array,
        kept_count: int,
        sources: IntegerArray,
        targets: IntegerArray,
        units: Float64Array,
    ) -> BodyConstraints:
        """
        Return the constraints between the bodies of the directions.

        Parameters
        ----------
        bodies : RigidBodies
            Bodies of the directions.
        positions : Float64Array
            Realized positions of all nodes, (node_count, 3).
        kept_count : int
            Number of kept nodes; the others are points.
        sources, targets : IntegerArray
            Nodes of each direction, (E,).
        units : Float64Array
            Realized unit direction of each direction, (E, 3).
        """
        node_count = len(positions)
        sizes = bodies.sizes
        member_bodies = bodies.body_indices
        member_nodes = bodies.nodes
        member_positions = positions[member_nodes]
        centroids = np.zeros((bodies.count, 3))
        np.add.at(centroids, member_bodies, member_positions)
        centroids /= np.maximum(sizes, 1)[:, np.newaxis]
        relative = member_positions - centroids[member_bodies]
        radii = np.sqrt(
            np.bincount(
                member_bodies,
                weights=np.sum(relative**2, axis=1),
                minlength=bodies.count,
            )
            / np.maximum(sizes, 1)
        )
        member_offsets = (
            relative / np.where(radii > 0.0, radii, 1.0)[member_bodies][:, np.newaxis]
        )
        order = np.lexsort((-sizes[member_bodies], member_nodes))
        is_primary = np.ones(len(order), dtype=np.bool_)
        is_primary[1:] = np.diff(member_nodes[order]) != 0
        primaries = order[is_primary]
        primary_members = np.full(node_count, -1, dtype=np.int64)
        primary_members[member_nodes[primaries]] = primaries
        node_groups = np.full(node_count, -1, dtype=np.int64)
        node_groups[member_nodes[primaries]] = member_bodies[primaries]
        edges = np.flatnonzero(~bodies.is_covered)
        used = np.unique(np.concatenate([sources[edges], targets[edges]]))
        free = used[node_groups[used] < 0]
        free_nodes = free[free < kept_count]
        free_points = free[free >= kept_count]
        node_groups[free_nodes] = bodies.count + np.arange(len(free_nodes))
        node_points = np.full(node_count, -1, dtype=np.int64)
        node_points[free_points] = np.arange(len(free_points))
        ties = order[~is_primary]
        tie_nodes = member_nodes[ties]
        edge_count = len(edges)
        tie_count = len(ties)
        rows = np.arange(edge_count + tie_count)
        edge_units = units[edges]
        weights = np.concatenate(
            [
                LinearAlgebra.cross_matrices(edge_units),
                np.broadcast_to(np.eye(3), (tie_count, 3, 3)),
            ]
        )
        # Edge terms: target +, source −; tie terms: other body +, primary −.
        nodes = np.concatenate([targets[edges], sources[edges]])
        edge_members = primary_members[nodes]
        is_body = edge_members >= 0
        term_groups = np.concatenate(
            [
                node_groups[nodes],
                member_bodies[ties],
                member_bodies[primary_members[tie_nodes]],
            ]
        )
        term_points = np.concatenate(
            [
                np.where(node_groups[nodes] < 0, node_points[nodes], -1),
                np.full(2 * tie_count, -1, dtype=np.int64),
            ]
        )
        edge_offsets = np.zeros((2 * edge_count, 3))
        edge_offsets[is_body] = member_offsets[edge_members[is_body]]
        term_offsets = np.concatenate(
            [
                edge_offsets,
                member_offsets[ties],
                member_offsets[primary_members[tie_nodes]],
            ]
        )
        signs = np.concatenate(
            [
                np.ones(edge_count),
                -np.ones(edge_count),
                np.ones(tie_count),
                -np.ones(tie_count),
            ]
        )
        term_rows = np.concatenate(
            [
                rows[:edge_count],
                rows[:edge_count],
                rows[edge_count:],
                rows[edge_count:],
            ]
        )
        return cls(
            body_sizes=sizes,
            free_nodes=free_nodes,
            node_groups=node_groups,
            point_count=len(free_points),
            weights=weights,
            units=np.concatenate([edge_units, np.zeros((tie_count, 3))]),
            term_rows=term_rows,
            term_signs=signs,
            term_groups=term_groups,
            term_points=term_points,
            term_offsets=term_offsets,
        )

    @property
    def body_count(self) -> int:
        """Return the number of bodies B."""
        return len(self.body_sizes)

    @property
    def group_count(self) -> int:
        """Return the number of groups, bodies and free kept nodes."""
        return self.body_count + len(self.free_nodes)

    @property
    def row_count(self) -> int:
        """Return the number of constraints R."""
        return len(self.weights)

    @property
    def variable_sizes(self) -> IntegerArray:
        """Return the number of unknowns of each group, (G,)."""
        return np.concatenate(
            [
                np.full(self.body_count, 4, dtype=np.int64),
                np.full(len(self.free_nodes), 3, dtype=np.int64),
            ]
        )

    def reduced_matrix(
        self,
        is_active_row: BoolArray,
        is_scale_row: BoolArray,
        groups: IntegerArray,
        points: IntegerArray,
    ) -> Float64Array:
        """
        Return the normal matrix of the active constraints over the groups' unknowns.

        Parameters
        ----------
        is_active_row : BoolArray
            Whether each constraint is used, (R,); its groups and points must be
            among those given.
        is_scale_row : BoolArray
            Whether each constraint also fixes the length along its direction,
            (R,), to fix the scale at a free root.
        groups : IntegerArray
            Groups whose unknowns are kept, in order.
        points : IntegerArray
            Free points eliminated, whose rays spread.
        """
        sizes = self.variable_sizes
        group_starts = np.full(self.group_count, -1, dtype=np.int64)
        group_starts[groups] = np.concatenate([[0], np.cumsum(sizes[groups])[:-1]])
        size = int(sizes[groups].sum())
        point_starts = np.full(self.point_count, -1, dtype=np.int64)
        point_starts[points] = size + 3 * np.arange(len(points))
        active = np.flatnonzero(is_active_row)
        local_rows = np.full(self.row_count, -1, dtype=np.int64)
        local_rows[active] = np.arange(len(active))
        weights = self.weights[active] + np.where(
            is_scale_row[active][:, np.newaxis, np.newaxis],
            self.units[active][:, :, np.newaxis] * self.units[active][:, np.newaxis, :],
            0.0,
        )
        terms = np.flatnonzero(is_active_row[self.term_rows])
        term_rows = local_rows[self.term_rows[terms]]
        signed = weights[term_rows] * self.term_signs[terms][:, np.newaxis, np.newaxis]
        term_groups = self.term_groups[terms]
        is_body = (term_groups >= 0) & (term_groups < self.body_count)
        is_group = term_groups >= 0
        starts = np.empty(len(terms), dtype=np.int64)
        starts[is_group] = group_starts[term_groups[is_group]]
        starts[~is_group] = point_starts[self.term_points[terms][~is_group]]
        # Blocks W [I | q] for body terms and W for the others.
        row_indices = (
            3 * term_rows[:, np.newaxis, np.newaxis]
            + np.arange(3)[np.newaxis, :, np.newaxis]
        )
        translation_rows = np.broadcast_to(row_indices, signed.shape)
        translation_columns = np.broadcast_to(
            starts[:, np.newaxis, np.newaxis] + np.arange(3)[np.newaxis, np.newaxis, :],
            signed.shape,
        )
        scale_values = (
            signed[is_body] @ self.term_offsets[terms][is_body][:, :, np.newaxis]
        )[:, :, 0]
        body_rows = row_indices[is_body][:, :, 0]
        body_columns = np.broadcast_to(
            (starts[is_body] + 3)[:, np.newaxis], body_rows.shape
        )
        width = size + 3 * len(points)
        matrix = sparse.csr_matrix(
            (
                np.concatenate([signed.ravel(), scale_values.ravel()]),
                (
                    np.concatenate([translation_rows.ravel(), body_rows.ravel()]),
                    np.concatenate([translation_columns.ravel(), body_columns.ravel()]),
                ),
            ),
            shape=(3 * len(active), width),
        )
        point_rows = np.full(3 * len(active), -1, dtype=np.int64)
        point_terms = terms[~is_group]
        point_rows.reshape(-1, 3)[local_rows[self.term_rows[point_terms]]] = (
            starts[~is_group][:, np.newaxis] - size
        ) // 3
        columns = sparse.csr_matrix(matrix[:, :size])
        direct = sparse.csr_matrix(columns[point_rows < 0])
        reduced = np.asarray((direct.T @ direct).toarray(), dtype=np.float64)
        ray_counts = np.bincount(
            point_rows[::3][point_rows[::3] >= 0], minlength=len(points)
        )
        batches = np.cumsum(ray_counts**2) // _BLOCK_LIMIT
        for batch in range(int(np.max(batches, initial=-1)) + 1):
            chosen = np.flatnonzero(np.equal(batches, batch))
            if len(chosen) == 0:
                continue
            first_point = int(np.min(chosen))
            is_beyond = point_rows >= first_point + len(chosen)
            is_row = (point_rows >= first_point) & ~is_beyond
            block = cast(sparse.csr_matrix, matrix[is_row])
            first = size + 3 * first_point
            basis = self._orthonormal(
                sparse.csr_matrix(block[:, first : first + 3 * len(chosen)])
            )
            self._add_unabsorbed(
                reduced,
                sparse.csr_matrix(block[:, :size]),
                basis,
                point_rows[is_row] - first_point,
            )
        return reduced

    @staticmethod
    def _add_unabsorbed(
        reduced: Float64Array,
        kept: sparse.csr_matrix,
        basis: sparse.csr_matrix,
        row_points: IntegerArray,
    ) -> None:
        """
        Add the normal matrix of what no motion of the points makes up for.

        That part, the constraints (3 E, U) on the kept unknowns less their component
        in the basis (3 E, 3 P) of the points' motions, is formed itself, since the
        difference of two normal matrices would lose the weakest constraints to
        rounding. Its rows hold the unknowns of all rays of their point, so for points
        of many rays its product is cubic in them, which only a dense one affords.
        Only the rows of those points, given by the point of each row (3 E,), enter
        the dense product: the others, however many, would fill it with zeros.
        """
        absorbed = sparse.csr_matrix(basis.T @ kept)
        column_count = len(np.unique(np.asarray(kept.indices, dtype=np.int64)))
        widths = np.max(np.diff(absorbed.indptr).reshape(-1, 3), axis=1)
        is_wide = _DENSE_SPEEDUP * widths.astype(np.float64) ** 2 >= column_count**2
        is_wide_row = is_wide[row_points]
        narrow_kept = sparse.csr_matrix(kept[~is_wide_row])
        rest = sparse.csr_matrix(narrow_kept - basis[~is_wide_row] @ absorbed)
        reduced += np.asarray((rest.T @ rest).toarray(), dtype=np.float64)
        if not np.any(is_wide):
            return
        wide_kept = sparse.csr_matrix(kept[is_wide_row])
        columns = np.unique(np.asarray(wide_kept.indices, dtype=np.int64))
        dense = np.asarray(wide_kept[:, columns].toarray(), dtype=np.float64)
        motions = np.flatnonzero(np.repeat(is_wide, 3))
        dense -= (
            basis[is_wide_row][:, motions] @ absorbed[motions][:, columns].toarray()
        )
        reduced[np.ix_(columns, columns)] += dense.T @ dense

    @staticmethod
    def _orthonormal(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """
        Return an orthonormal basis of the columns of each point, (3 E, 3 P).

        Two passes that scale the principal axes of each point's columns, the second
        to restore the orthogonality that the first loses for nearly parallel rays.
        A direction that the rays of a point leave free has no column.
        """
        count = matrix.shape[1] // 3
        shape = (count, 3, 3)
        rows = np.broadcast_to(np.arange(3 * count).reshape(count, 3, 1), shape).ravel()
        columns = np.broadcast_to(
            np.arange(3 * count).reshape(count, 1, 3), shape
        ).ravel()
        basis = matrix
        for _ in range(2):
            normal = sparse.coo_matrix(basis.T @ basis)
            blocks = np.zeros(shape)
            local = np.asarray(normal.row, dtype=np.int64)
            blocks[
                local // 3, local % 3, np.asarray(normal.col, dtype=np.int64) % 3
            ] = normal.data
            values, axes = np.linalg.eigh(blocks)
            is_kept = values > _PARALLEL_TOLERANCE * values[:, 2:]
            factors = np.where(
                is_kept, 1.0 / np.sqrt(np.where(is_kept, values, 1.0)), 0.0
            )
            basis = sparse.csr_matrix(
                basis
                @ sparse.csr_matrix(
                    ((axes * factors[:, np.newaxis, :]).ravel(), (rows, columns)),
                    shape=(3 * count, 3 * count),
                )
            )
        return basis
