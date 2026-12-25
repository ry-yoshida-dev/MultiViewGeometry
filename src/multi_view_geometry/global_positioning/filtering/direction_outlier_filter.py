from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray

from ...graph_edges import GraphEdges
from ...least_absolute_deviations import AdmmL1Solver, L1Problem, L1Solver
from ...linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..relative_directions import RelativeDirections
from .direction_ordering import DirectionOrdering


@dataclass(frozen=True)
class DirectionOutlierFilter:
    """
    1DSfM's filter of relative directions: random 1D projections, each ordering the cameras.

    Projected on an axis, consistent directions between camera centers order the
    cameras along it, so that every projected direction points from an earlier
    camera to a later one. Each round draws an axis, orients each measurement by
    the sign of its projection with the projection's magnitude as weight, and
    orders the cameras, by Theia's greedy minimum feedback arc set or by a
    least absolute deviations fit (:class:`DirectionOrdering`). A measurement that
    points backward in the order adds the magnitude of its projection to its
    inconsistency, and a measurement whose inconsistency exceeds the tolerance
    times the number of rounds is rejected (Wilson and Snavely, "Robust Global
    Translations with 1DSfM", ECCV 2014; Theia's
    ``FilterViewPairsFromRelativeTranslation``).

    The axes are drawn, as in Theia, from a normal distribution per coordinate
    fitted to the measured directions, which favors the axes along which the
    cameras spread, and normalized. Theia passes the variance of each coordinate
    where its generator expects the standard deviation; here the standard
    deviation is used. The measurement weights are not used.

    The filter needs well-connected graphs and rejects consistent measurements
    too. With the greedy order, on 60 cameras of degree 20 with a tenth of the
    directions reversed, it keeps 4 to 9 of 44 to 72 reversed directions and
    rejects 57 to 92 of about 490 consistent ones; on 500 cameras of degree 8
    to 32 with 10 to 30 percent directions drawn at random, it keeps a third to
    a half of the outliers and rejects 8 to 17 percent of the inliers, since
    the greedy order is far from the true one once outliers cross it. The
    least absolute deviations order comes close to the true order's 27 percent
    of outliers kept; see :class:`DirectionOrdering`.

    The filter is not part of :class:`GlobalPositioner`; a caller filters the
    directions first::

        kept = directions.subset(DirectionOutlierFilter().inlier_mask(directions))

    Parameters
    ----------
    iterations : int, default 48
        Number of projections. Theia's ``num_iterations``, which it recommends
        above 40.
    tolerance : float, default 0.08
        Mean inconsistency per projection above which a measurement is rejected,
        ``τ`` of the paper. Theia's ``translation_projection_tolerance``.
    seed : int, default 0
        Seed of the axes.
    ordering_method : DirectionOrdering, default DirectionOrdering.LEAST_ABSOLUTE_DEVIATIONS
        Order of the cameras along each axis. Theia's is the greedy one.
    l1_solver : L1Solver, default AdmmL1Solver(initial_iterations=300, max_iterations=300)
        Solver of the least absolute deviations order.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of its normal equations.

    Raises
    ------
    ValueError
        If the number of projections is not positive or the tolerance not
        positive and finite.
    """

    iterations: int = 48
    tolerance: float = 0.08
    seed: int = 0
    ordering_method: DirectionOrdering = DirectionOrdering.LEAST_ABSOLUTE_DEVIATIONS
    l1_solver: L1Solver = field(
        default_factory=lambda: AdmmL1Solver(initial_iterations=300, max_iterations=300)
    )
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.iterations < 1:
            raise ValueError(
                f"Invalid iterations: must be positive, got {self.iterations}."
            )
        if not (np.isfinite(self.tolerance) and self.tolerance > 0.0):
            raise ValueError(
                f"Invalid tolerance: must be positive and finite, got {self.tolerance}."
            )

    def inconsistencies(self, directions: RelativeDirections) -> Float64Array:
        """
        Return the summed inconsistency of each measurement over the projections.

        Parameters
        ----------
        directions : RelativeDirections
            Measurements to examine.

        Returns
        -------
        Float64Array
            Sum over the projections of the magnitude of each measurement's
            projection when it points backward in the order, (E,).
        """
        totals = np.zeros(directions.count)
        if directions.count < 2:
            return totals
        mean = directions.directions.mean(axis=0)
        deviation = directions.directions.std(axis=0, ddof=1)
        generator = np.random.default_rng(self.seed)
        axes = generator.normal(mean, deviation, size=(self.iterations, 3))
        norms = np.linalg.norm(axes, axis=1)
        axes = axes[norms > 0.0] / norms[norms > 0.0, np.newaxis]
        projections = directions.directions @ axes.T
        pairs = directions.pairs
        orders = self.orderings(pairs, projections, directions.camera_count)
        steps = orders[pairs[:, 1]] - orders[pairs[:, 0]]
        is_backward = ((steps < 0) & (projections > 0.0)) | (
            (steps > 0) & (projections < 0.0)
        )
        return np.sum(np.where(is_backward, np.abs(projections), 0.0), axis=1)

    def orderings(
        self, pairs: IntegerArray, projections: Float64Array, camera_count: int
    ) -> IntegerArray:
        """
        Return the position of each camera in the order along each axis.

        Parameters
        ----------
        pairs : IntegerArray
            Cameras (i, j) of each measurement, (E, 2).
        projections : Float64Array
            Projection of the direction from i to j on each axis, (E, A).
        camera_count : int
            Number of cameras N.

        Returns
        -------
        IntegerArray
            Position of each camera along each axis, a permutation of 0..N−1
            per column, (N, A).
        """
        columns = cast("list[Float64Array]", list(projections.T))
        orders = np.zeros((camera_count, len(columns)), dtype=np.int64)
        match self.ordering_method:
            case DirectionOrdering.GREEDY:
                for index, column in enumerate(columns):
                    orders[:, index] = self.ordering(pairs, column, camera_count)
            case DirectionOrdering.LEAST_ABSOLUTE_DEVIATIONS:
                positions = cast(
                    "list[Float64Array]",
                    list(self._fitted_positions(pairs, projections, camera_count).T),
                )
                for index, (column, priorities) in enumerate(
                    zip(columns, positions, strict=True)
                ):
                    orders[:, index] = self.ordering(
                        pairs, column, camera_count, priorities
                    )
        return orders

    def _fitted_positions(
        self, pairs: IntegerArray, projections: Float64Array, camera_count: int
    ) -> Float64Array:
        # Positions minimizing Σ |x_j − x_i − p_ij| per axis, the smallest camera
        # of each connected component at zero.
        graph = GraphEdges(pairs, camera_count)
        is_free = np.ones(camera_count, dtype=np.bool_)
        is_free[graph.component_roots] = False
        columns = np.full(camera_count, -1, dtype=np.int64)
        columns[is_free] = np.arange(int(is_free.sum()))
        count = len(pairs)
        ends = pairs.ravel()
        signs = np.tile([-1.0, 1.0], count)
        is_kept = is_free[ends]
        matrix = sparse.csr_array(
            (
                signs[is_kept],
                (np.repeat(np.arange(count), 2)[is_kept], columns[ends[is_kept]]),
            ),
            shape=(count, int(is_free.sum())),
        )
        solution = self.l1_solver.solve(
            L1Problem(matrix, self.linear_solver), projections
        )
        positions = np.zeros((camera_count, projections.shape[1]))
        positions[is_free] = solution.values
        return positions

    def inlier_mask(self, directions: RelativeDirections) -> BoolArray:
        """
        Return whether each measurement is kept.

        Parameters
        ----------
        directions : RelativeDirections
            Measurements to examine.

        Returns
        -------
        BoolArray
            Whether the inconsistency of each measurement is at most the
            tolerance times the number of projections, (E,).
        """
        limit = self.tolerance * self.iterations
        return self.inconsistencies(directions) <= limit

    @staticmethod
    def ordering(
        pairs: IntegerArray,
        projections: Float64Array,
        camera_count: int,
        priorities: Float64Array | None = None,
    ) -> IntegerArray:
        """
        Return the position of each camera in a greedy minimum feedback arc set order.

        A camera without incoming measurements comes next if there is one,
        otherwise the camera with the largest ``(outgoing + 1) / (incoming + 1)``
        weight; with priorities, the one with the smallest priority among the
        former, or among all cameras left if there is none.

        Parameters
        ----------
        pairs : IntegerArray
            Cameras (i, j) of each measurement, (E, 2).
        projections : Float64Array
            Projection of the direction from i to j on the axis, (E,). A positive
            projection orients the measurement from i to j, any other from j to i,
            with the magnitude as weight.
        camera_count : int
            Number of cameras N.
        priorities : Float64Array | None, default None
            Priority of each camera, (N,), smaller first.

        Returns
        -------
        IntegerArray
            Position of each camera in the order, a permutation of 0..N−1, (N,).
        """
        is_forward = projections > 0.0
        sources = np.where(is_forward, pairs[:, 0], pairs[:, 1])
        targets = np.where(is_forward, pairs[:, 1], pairs[:, 0])
        weights = np.abs(projections)
        outgoing = np.bincount(sources, weights, minlength=camera_count)
        incoming = np.bincount(targets, weights, minlength=camera_count)
        incoming_count = np.bincount(targets, minlength=camera_count)
        by_source = np.argsort(sources, kind="stable")
        source_starts = np.searchsorted(sources[by_source], np.arange(camera_count + 1))
        by_target = np.argsort(targets, kind="stable")
        target_starts = np.searchsorted(targets[by_target], np.arange(camera_count + 1))
        is_remaining = np.ones(camera_count, dtype=bool)
        order = np.zeros(camera_count, dtype=np.int64)
        for position in range(camera_count):
            unordered_sources = np.flatnonzero(
                is_remaining & np.equal(incoming_count, 0)
            )
            if priorities is not None:
                candidates = (
                    unordered_sources
                    if len(unordered_sources) > 0
                    else np.flatnonzero(is_remaining)
                )
                best = int(np.argmin(priorities[candidates]))
                camera = int(candidates.item(best))
            elif len(unordered_sources) > 0:
                camera = int(unordered_sources.item(0))
            else:
                scores = np.where(
                    is_remaining, (outgoing + 1.0) / (incoming + 1.0), -np.inf
                )
                camera = int(np.argmax(scores))
            order[camera] = position
            is_remaining[camera] = False
            leaving = by_source[source_starts[camera] : source_starts[camera + 1]]
            np.subtract.at(incoming, targets[leaving], weights[leaving])
            np.subtract.at(incoming_count, targets[leaving], 1)
            entering = by_target[target_starts[camera] : target_starts[camera + 1]]
            np.subtract.at(outgoing, sources[entering], weights[entering])
        return order
