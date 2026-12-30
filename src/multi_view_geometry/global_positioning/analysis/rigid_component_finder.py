from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpstrf
from scipy.sparse.csgraph import connected_components

from ...linear_algebra import LinearAlgebra
from ..direction_graph import DirectionGraph
from .body_constraints import BodyConstraints
from .direction_spread import DirectionSpread
from .rigid_body_finder import RigidBodyFinder
from .rigid_components import RigidComponents


@dataclass(frozen=True)
class RigidComponentFinder:
    """
    Finds the parallel rigid components of positioned nodes: groups whose directions fix their shape.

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
    realizes, in two stages.

    1. Points whose realized rays spread by less than the minimum angle of
       point determination are left out: they fix nothing across their rays,
       and leaving out measurements can only split components, never join
       them. A point escaped far along an outlier ray is one.
    2. Local rules (``RigidBodyFinder``) merge the nodes into rigid bodies, each
       decision involving at most four nodes: a triangle strip of thousands of
       nearly collinear cameras, whose reduced matrix has pivots falling as
       ``n⁻⁴`` (1e-11 at 2000 cameras, below a rounding-level threshold),
       becomes one body without any global factorization.

    Whatever the rules leave apart is decided numerically on the bodies'
    motions (``BodyConstraints``): in each connected component one body, or one
    free node and its distance to a neighbor, is fixed, the free points are
    eliminated exactly, and a pivoted Cholesky factorization of the Jacobi-
    scaled matrix gives its null space. The groups that no null vector moves
    form the rigid component of the fixed one; the rest is examined again on
    its own, until every group belongs to a component or a round limit is
    reached, after which every remaining group is a component of its own.
    With more unknowns than the size limit, each body is a component of its
    own, which may split rigid groups but never joins flexible ones.

    Parameters
    ----------
    bodies : RigidBodyFinder, default RigidBodyFinder()
        Local rules of the first stage.
    max_dense_size : int, default 6000
        Largest number of unknowns of the numerical stage, four per body and
        three per free camera: the dense matrix of 6000 takes 290 MB and its
        factorization about half a second.
    tolerance : float, default 1e-6
        Largest displacement of a group in a null vector of unit largest entry
        for it to count as unmoved.
    pivot_tolerance : float, default 1e-10
        Smallest pivot of the Jacobi-scaled matrix, whose diagonal is one,
        and smallest entry of its diagonal before the scaling, that counts as
        nonzero. An exact flex leaves a pivot at the rounding
        level, near 1e-13 for a few thousand unknowns; a larger threshold can
        only call an ill-conditioned rigid structure flexible, which splits it.
    max_rounds : int, default 20
        Largest number of factorizations.

    Raises
    ------
    ValueError
        If the size is negative, a tolerance not in (0, 1), or the round limit
        not positive.
    """

    bodies: RigidBodyFinder = field(default_factory=RigidBodyFinder)
    max_dense_size: int = 6000
    tolerance: float = 1e-6
    pivot_tolerance: float = 1e-10
    max_rounds: int = 20

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_dense_size < 0:
            raise ValueError(
                f"Invalid max_dense_size: must not be negative, got {self.max_dense_size}."
            )
        for name, value in (
            ("tolerance", self.tolerance),
            ("pivot_tolerance", self.pivot_tolerance),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"Invalid {name}: must lie in (0, 1), got {value}.")
        if self.max_rounds < 1:
            raise ValueError(
                f"Invalid max_rounds: must be positive, got {self.max_rounds}."
            )

    def components(
        self,
        graph: DirectionGraph,
        positions: Float64Array,
        minimum_spread_angle: float,
    ) -> RigidComponents:
        """
        Return the parallel rigid component of each kept node.

        Components are numbered 0, 1, ... in the order of their smallest node;
        kept nodes without usable measurements get -1. A node alone in its
        component is not fixed by its directions.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Solved positions of all nodes, (node_count, 3).
        minimum_spread_angle : float
            Smallest spread in radians of a point's realized rays for it to
            take part.
        """
        kept_count = graph.kept_count
        differences = positions[graph.targets] - positions[graph.sources]
        lengths = LinearAlgebra.norms(differences)
        is_usable = np.isfinite(lengths) & (lengths > 0.0)
        units = differences / np.where(is_usable, lengths, 1.0)[:, np.newaxis]
        is_point = graph.targets >= kept_count
        is_point_ray = is_usable & is_point
        spreads = DirectionSpread.angles(
            graph.targets[is_point_ray], units[is_point_ray], graph.node_count
        )
        is_usable &= ~is_point | (spreads[graph.targets] >= minimum_spread_angle)
        edges = np.flatnonzero(is_usable)
        sources, targets = graph.sources[edges], graph.targets[edges]
        bodies = self.bodies.find(graph.node_count, sources, targets, units[edges])
        constraints = BodyConstraints.from_bodies(
            bodies, positions, kept_count, sources, targets, units[edges]
        )
        is_exact = int(constraints.variable_sizes.sum()) <= self.max_dense_size
        if is_exact:
            group_labels = self._group_labels(constraints, minimum_spread_angle)
        else:
            group_labels = np.arange(constraints.group_count)
        groups = constraints.node_groups[:kept_count]
        labels = np.full(kept_count, -1, dtype=np.int64)
        labels[groups >= 0] = group_labels[groups[groups >= 0]]
        return RigidComponents(self._renumbered(labels), is_exact)

    def _group_labels(
        self, constraints: BodyConstraints, minimum_spread_angle: float
    ) -> IntegerArray:
        # The component of each group, by rounds of rigidity with roots.
        group_count = constraints.group_count
        labels = np.full(group_count, -1, dtype=np.int64)
        is_remaining = np.ones(group_count, dtype=np.bool_)
        count = 0
        for _ in range(self.max_rounds):
            if not np.any(is_remaining):
                break
            is_assigned, keys = self._rigid_with_roots(
                constraints, is_remaining, minimum_spread_angle
            )
            assigned, inverse = np.unique(keys[is_assigned], return_inverse=True)
            labels[is_assigned] = count + inverse
            count += len(assigned)
            is_remaining &= ~is_assigned
        remaining = np.flatnonzero(is_remaining)
        labels[remaining] = count + np.arange(len(remaining))
        return labels

    def _rigid_with_roots(
        self,
        constraints: BodyConstraints,
        is_remaining: BoolArray,
        minimum_spread_angle: float,
    ) -> tuple[BoolArray, IntegerArray]:
        # The remaining groups that no flex moves relative to the root of their
        # connected component, with a key shared by the groups of one component.
        term_rows = constraints.term_rows
        term_groups = constraints.term_groups
        term_points = constraints.term_points
        is_group_term = term_groups >= 0
        is_active = np.ones(constraints.row_count, dtype=np.bool_)
        np.logical_and.at(
            is_active,
            term_rows[is_group_term],
            is_remaining[term_groups[is_group_term]],
        )
        # A point takes part while its active rays still spread.
        point_terms = np.flatnonzero(~is_group_term & is_active[term_rows])
        point_spreads = DirectionSpread.angles(
            term_points[point_terms],
            constraints.units[term_rows[point_terms]],
            constraints.point_count,
        )
        is_used_point = point_spreads >= minimum_spread_angle
        np.logical_and.at(
            is_active,
            term_rows[~is_group_term],
            is_used_point[term_points[~is_group_term]],
        )
        group_count = constraints.group_count
        active_terms = np.flatnonzero(is_active[term_rows])
        vertices = np.where(
            is_group_term[active_terms],
            term_groups[active_terms],
            group_count + term_points[active_terms],
        )
        order = np.argsort(term_rows[active_terms], kind="stable")
        ends = vertices[order].reshape(-1, 2)
        vertex_count = group_count + constraints.point_count
        linked = sparse.csr_matrix(
            (np.ones(len(ends)), (ends[:, 0], ends[:, 1])),
            shape=(vertex_count, vertex_count),
        )
        _, components = connected_components(linked, directed=False)
        group_components = np.asarray(components[:group_count], dtype=np.int64)
        has_rows = np.zeros(vertex_count, dtype=np.bool_)
        has_rows[vertices] = True
        is_linked = has_rows[:group_count] & is_remaining
        is_assigned = is_remaining & ~is_linked
        groups = np.flatnonzero(is_linked)
        alone_keys = -1 - np.arange(group_count)
        if len(groups) == 0:
            return (is_assigned, alone_keys)
        roots = self._roots(constraints, groups, group_components)
        is_root = np.zeros(group_count, dtype=np.bool_)
        is_root[roots] = True
        is_scale_row = self._scale_rows(constraints, is_active, roots)
        points = np.flatnonzero(has_rows[group_count:])
        matrix = constraints.reduced_matrix(is_active, is_scale_row, groups, points)
        sizes = constraints.variable_sizes[groups]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        fixed_sizes = np.where(
            is_root[groups], np.where(groups < constraints.body_count, 4, 3), 0
        )
        unknown_groups = np.repeat(np.arange(len(groups)), sizes)
        is_fixed = (
            np.arange(len(matrix)) - starts[unknown_groups]
            < fixed_sizes[unknown_groups]
        )
        matrix[is_fixed, :] = 0.0
        matrix[:, is_fixed] = 0.0
        matrix[is_fixed, is_fixed] = 1.0
        is_moved_unknown = self._moved(matrix)
        is_moved = np.logical_or.reduceat(is_moved_unknown, starts)
        is_assigned[groups[~is_moved]] = True
        # Groups alone keep a component of their own.
        return (is_assigned, np.where(is_linked, group_components, alone_keys))

    @staticmethod
    def _roots(
        constraints: BodyConstraints,
        groups: IntegerArray,
        components: IntegerArray,
    ) -> IntegerArray:
        # The largest body of each component, or its first free node.
        body_count = constraints.body_count
        sizes = np.where(
            groups < body_count,
            constraints.body_sizes[np.minimum(groups, body_count - 1)]
            if body_count
            else 0,
            0,
        )
        order = np.lexsort((groups, -sizes, components[groups]))
        ordered = components[groups][order]
        is_first = np.ones(len(order), dtype=np.bool_)
        is_first[1:] = np.diff(ordered) != 0
        return groups[order][is_first]

    @staticmethod
    def _scale_rows(
        constraints: BodyConstraints, is_active: BoolArray, roots: IntegerArray
    ) -> BoolArray:
        # One active direction at each free root, which fixes the scale.
        is_scale_row = np.zeros(constraints.row_count, dtype=np.bool_)
        free_roots = roots[roots >= constraints.body_count]
        if len(free_roots) == 0:
            return is_scale_row
        is_free_root = np.zeros(constraints.group_count, dtype=np.bool_)
        is_free_root[free_roots] = True
        term_groups = constraints.term_groups
        candidates = np.flatnonzero(
            (term_groups >= 0)
            & is_free_root[np.maximum(term_groups, 0)]
            & is_active[constraints.term_rows]
        )
        _, first = np.unique(term_groups[candidates], return_index=True)
        is_scale_row[constraints.term_rows[candidates[first]]] = True
        return is_scale_row

    def _moved(self, matrix: Float64Array) -> BoolArray:
        # Whether each unknown moves in some null vector of the matrix.
        size = len(matrix)
        diagonal = np.diagonal(matrix)
        # The constraints have unit size. What an unknown keeps of them below the
        # threshold is rounding, such as across the plane of a camera's directions
        # when that plane is one of the axes, and the scaling would make it a
        # constraint like the others.
        is_constrained = diagonal > self.pivot_tolerance
        scales = np.sqrt(np.where(is_constrained, diagonal, 1.0))
        normalized = matrix / (scales[:, np.newaxis] * scales[np.newaxis, :])
        normalized[~is_constrained, :] = 0.0
        normalized[:, ~is_constrained] = 0.0
        factor, pivots, rank, _ = dpstrf(normalized, lower=0, tol=self.pivot_tolerance)
        if rank >= size:
            return np.zeros(size, dtype=np.bool_)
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
        return np.max(np.abs(null), axis=1) > self.tolerance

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
