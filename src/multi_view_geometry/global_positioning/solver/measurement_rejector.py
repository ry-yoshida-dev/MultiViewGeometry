from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra
from ...triangulation import RayTriangulator, TriangulationMethod
from ...view_rays import ViewRays
from ..analysis.direction_spread import DirectionSpread
from ..direction_graph import DirectionGraph
from .rejection_scope import RejectionScope


@dataclass(frozen=True)
class MeasurementRejector:
    """
    Rejects rays to points from a positioning solve while they stay inconsistent with it.

    The positioning cost is bounded per measurement, and the cost keeps
    decreasing as points slide far away, where their rays turn nearly parallel
    and the camera positions no longer matter to them: on a ring of 500
    cameras seen through tracks of four views with 10 percent outlier rays, 100
    steps leave 366 points beyond 100 scene radii, 1000 steps 1228, and the
    largest camera error grows from 0.21 to 1.59. GLOMAP relies on its limit of
    100 steps and filters the tracks by angle afterwards. Here a ray to a point
    leaves the solve once it has been inconsistent for a number of consecutive
    accepted steps, the track filter brought forward:

    - its realized direction is farther than the maximum angle from the
      measured one, a node behind its ray among them;
    - or it ends at a point whose consistent rays spread by less than the
      minimum angle, which fixes nothing across them.

    Nothing is inconsistent while the median angle of the rays left exceeds
    the maximum, so that a random start far from any solution loses nothing.
    Directions between cameras never leave: they cannot escape, and rejecting
    them would make the convex LUD problem depend on its path; their outliers
    are the robust kernel's and :class:`DirectionOutlierFilter`'s.

    Under the default :attr:`RejectionScope.POINT` a point pulled away along
    an outlier ray loses its inlier rays too, 37 percent of the inlier rays on
    the ring above; :attr:`RejectionScope.RAY` drops only the outlier, at the
    cost measured there.

    On the ring above, with GLOMAP's 100 steps, rejection with the defaults
    leaves no point beyond 100 scene radii and lowers the median and largest
    camera errors from 0.047 and 0.21 to 0.030 and 0.085, against 0.045 and
    0.089 for the same scene without outliers, where the drop of 37 percent of
    the inlier rays changes the solve's path; with 1000 steps the largest
    error is 0.21 instead of 1.59, bounded but not removed. Longer solves
    still drift: even without outliers the cost is flat
    enough that its minimum, reached after 63 steps, has twice the camera error
    of the tenth step at the same cost to four digits. A threshold that also
    follows ten times the median angle rejected later and left 0.034 and 0.12;
    keeping the points of low spread left 145 of them beyond 100 radii. From
    a random start, which fails on this scene either way, the median error is
    0.99 with rejection and 0.47 without.

    Parameters
    ----------
    max_angle : float, default 3 degrees in radians
        Largest angle between a measured and a realized direction.
    minimum_spread_angle : float, default 1 degree in radians
        Smallest spread of a point's consistent rays.
    step_count : int, default 3
        Consecutive accepted steps of inconsistency after which a measurement
        leaves.
    scope : RejectionScope, default RejectionScope.POINT
        Whether an inconsistent point loses all its rays or its outlier only.

    Raises
    ------
    ValueError
        If an angle is not in (0, π) or the step count not positive.
    """

    max_angle: float = math.radians(3.0)
    minimum_spread_angle: float = math.radians(1.0)
    step_count: int = 3
    scope: RejectionScope = RejectionScope.POINT

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("max_angle", self.max_angle),
            ("minimum_spread_angle", self.minimum_spread_angle),
        ):
            if not 0.0 < value < math.pi:
                raise ValueError(f"Invalid {name}: must lie in (0, π), got {value}.")
        if self.step_count < 1:
            raise ValueError(
                f"Invalid step_count: must be positive, got {self.step_count}."
            )

    def inconsistencies(
        self, graph: DirectionGraph, positions: Float64Array, is_used: BoolArray
    ) -> BoolArray:
        """
        Return whether each measurement is a ray inconsistent with the positions, (E,).

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Positions of all nodes, (node_count, 3).
        is_used : BoolArray
            Whether each measurement is still in the solve, (E,); the others
            count neither in the median nor in the spreads.
        """
        is_ray = is_used & (graph.targets >= graph.kept_count)
        differences = positions[graph.targets] - positions[graph.sources]
        lengths = LinearAlgebra.norms(differences)
        units = differences / np.where(lengths > 0.0, lengths, 1.0)[:, np.newaxis]
        angles = np.arccos(
            np.clip(LinearAlgebra.dot(graph.directions, units), -1.0, 1.0)
        )
        if not np.any(is_ray) or np.median(angles[is_ray]) > self.max_angle:
            return np.zeros(graph.count, dtype=np.bool_)
        match self.scope:
            case RejectionScope.POINT:
                is_far = is_ray & ((angles > self.max_angle) | ~(lengths > 0.0))
                is_kept_ray = is_ray & ~is_far
                spreads = DirectionSpread.angles(
                    graph.targets[is_kept_ray], units[is_kept_ray], graph.node_count
                )
                return is_far | is_ray & (
                    spreads[graph.targets] < self.minimum_spread_angle
                )
            case RejectionScope.RAY:
                return self._ray_inconsistencies(graph, positions, is_ray)

    def _ray_inconsistencies(
        self, graph: DirectionGraph, positions: Float64Array, is_ray: BoolArray
    ) -> BoolArray:
        inconsistent = np.zeros(graph.count, dtype=np.bool_)
        rays = np.flatnonzero(is_ray)
        points, local = np.unique(graph.targets[rays], return_inverse=True)
        centers = positions[graph.sources[rays]]
        directions = graph.directions[rays]
        is_far, is_kept = self._outliers(centers, directions, local, len(points))
        spreads = DirectionSpread.angles(
            local[is_kept], directions[is_kept], len(points)
        )
        inconsistent[rays] = is_far | (spreads[local] < self.minimum_spread_angle)
        return inconsistent

    def reset(
        self, graph: DirectionGraph, positions: Float64Array, is_used: BoolArray
    ) -> Float64Array:
        """
        Return the positions with each point that left its rays moved back onto them.

        Under :attr:`RejectionScope.RAY`, a point moves to the triangulation
        of its used rays when that fits every one of them within the maximum
        angle and the point itself does not, as after it slid away along a
        ray that has since left; under :attr:`RejectionScope.POINT` the
        positions are returned as they are.

        Parameters
        ----------
        graph : DirectionGraph
            The measurements.
        positions : Float64Array
            Positions of all nodes, (node_count, 3).
        is_used : BoolArray
            Whether each measurement is still in the solve, (E,).
        """
        match self.scope:
            case RejectionScope.POINT:
                return positions
            case RejectionScope.RAY:
                pass
        is_ray = is_used & (graph.targets >= graph.kept_count)
        rays = np.flatnonzero(is_ray)
        if len(rays) == 0:
            return positions
        points, local = np.unique(graph.targets[rays], return_inverse=True)
        centers = positions[graph.sources[rays]]
        directions = graph.directions[rays]
        triangulated = self._triangulated(centers, directions, local, len(points))
        fitted = self._angles(centers, directions, triangulated[local])
        current = self._angles(centers, directions, positions[points][local])
        is_fitting = np.ones(len(points), dtype=np.bool_)
        np.logical_and.at(is_fitting, local, fitted <= self.max_angle)
        is_current = np.ones(len(points), dtype=np.bool_)
        np.logical_and.at(is_current, local, current <= self.max_angle)
        is_moved = is_fitting & ~is_current
        if not np.any(is_moved):
            return positions
        moved = positions.copy()
        moved[points[is_moved]] = triangulated[is_moved]
        return moved

    def _outliers(
        self,
        centers: Float64Array,
        directions: Float64Array,
        local: IntegerArray,
        point_count: int,
    ) -> tuple[BoolArray, BoolArray]:
        # The outlying ray of each point and the rays consistent without it.
        # A point is judged from its rays, not from where the solve has moved
        # it, since a point pulled away along an outlier ray turns its other
        # rays inconsistent with it. Of a point whose rays do not all meet,
        # the ray that the others' triangulation fits worst is the outlier, the
        # first whose removal lets the others meet; one at a time, so that a
        # point with several outliers loses them over several steps. A point
        # of two rays that do not meet loses both.
        triangulated = self._triangulated(centers, directions, local, point_count)
        residuals = self._angles(centers, directions, triangulated[local])
        is_kept = np.less_equal(residuals, self.max_angle)
        sizes = np.bincount(local, minlength=point_count)
        is_suspect = np.greater(np.bincount(local[~is_kept], minlength=point_count), 0)
        is_far = is_suspect[local] & np.equal(sizes[local], 2)
        candidates = np.flatnonzero(is_suspect[local] & (sizes[local] >= 3))
        if len(candidates) == 0:
            return (is_far, is_kept & ~is_far)
        candidates = candidates[np.argsort(local[candidates], kind="stable")]
        candidate_points = local[candidates]
        counts = sizes[candidate_points]
        starts = np.searchsorted(candidate_points, candidate_points)
        # Each candidate ray j is left out of a group of the other rays of its
        # point.
        left_out = np.repeat(np.arange(len(candidates)), counts)
        member = np.repeat(starts, counts) + (
            np.arange(len(left_out)) - np.repeat(np.cumsum(counts) - counts, counts)
        )
        is_other = np.not_equal(member, left_out)
        groups, others = left_out[is_other], candidates[member[is_other]]
        others_points = self._triangulated(
            centers[others], directions[others], groups, len(candidates)
        )
        left_residuals = self._angles(
            centers[candidates], directions[candidates], others_points
        )
        other_residuals = self._angles(
            centers[others], directions[others], others_points[groups]
        )
        worst_others = np.zeros(len(candidates))
        np.maximum.at(worst_others, groups, other_residuals)
        # Leaving out the ray that lets the others meet ranks first, by its
        # residual; then the others by theirs.
        scores = left_residuals + np.where(worst_others <= self.max_angle, np.pi, 0.0)
        order = np.lexsort((-scores, candidate_points))
        first = order[
            np.r_[True, candidate_points[order][1:] != candidate_points[order][:-1]]
        ]
        is_outlier = np.zeros(len(candidates), dtype=np.bool_)
        is_outlier[first] = left_residuals[first] > self.max_angle
        is_far[candidates[is_outlier]] = True
        reference = np.full(point_count, -1, dtype=np.int64)
        reference[candidate_points[first]] = first
        is_kept[candidates] = (
            self._angles(
                centers[candidates],
                directions[candidates],
                others_points[reference[candidate_points]],
            )
            <= self.max_angle
        ) & ~is_outlier
        return (is_far, is_kept & ~is_far)

    @staticmethod
    def _triangulated(
        centers: Float64Array,
        directions: Float64Array,
        local: IntegerArray,
        point_count: int,
    ) -> Float64Array:
        # Midpoints of the rays of each point, NaN where they do not determine one.
        triangulated = RayTriangulator(method=TriangulationMethod.MIDPOINT).triangulate(
            ViewRays(centers, directions), local, point_count
        )
        return np.where(
            triangulated.is_valid[:, np.newaxis], triangulated.points, np.nan
        )

    @staticmethod
    def _angles(
        centers: Float64Array, directions: Float64Array, points: Float64Array
    ) -> Float64Array:
        # Angle between each direction and the way to its point; π where the
        # point is missing or at the center.
        offsets = points - centers
        lengths = LinearAlgebra.norms(offsets)
        is_valid = np.all(np.isfinite(points), axis=1) & (lengths > 0.0)
        cosines = LinearAlgebra.dot(directions, offsets) / np.where(
            is_valid, lengths, 1.0
        )
        return np.where(is_valid, np.arccos(np.clip(cosines, -1.0, 1.0)), np.pi)
