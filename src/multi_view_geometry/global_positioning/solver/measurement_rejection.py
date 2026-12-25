from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ...linear_algebra import LinearAlgebra
from ..analysis.direction_spread import DirectionSpread
from ..direction_graph import DirectionGraph


@dataclass(frozen=True)
class MeasurementRejection:
    """
    Rays to points that leave a positioning solve while they stay inconsistent with it.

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

    On the ring above, with GLOMAP's 100 steps, rejection with the defaults
    leaves no point beyond 100 scene radii and lowers the median and largest
    camera errors from 0.047 and 0.21 to 0.030 and 0.085, those of the same
    scene without outliers; with 1000 steps the largest error is 0.21 instead
    of 1.59. Longer solves still drift: even without outliers the cost is flat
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

    Raises
    ------
    ValueError
        If an angle is not in (0, π) or the step count not positive.
    """

    max_angle: float = math.radians(3.0)
    minimum_spread_angle: float = math.radians(1.0)
    step_count: int = 3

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
        is_far = is_ray & ((angles > self.max_angle) | ~(lengths > 0.0))
        is_kept_ray = is_ray & ~is_far
        spreads = DirectionSpread.angles(
            graph.targets[is_kept_ray], units[is_kept_ray], graph.node_count
        )
        return is_far | is_ray & (spreads[graph.targets] < self.minimum_spread_angle)
