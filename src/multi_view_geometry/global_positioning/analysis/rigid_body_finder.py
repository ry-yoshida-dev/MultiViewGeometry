from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra
from .body_registry import BodyRegistry
from .rigid_bodies import RigidBodies
from .rigid_body_grower import RigidBodyGrower


@dataclass(frozen=True)
class RigidBodyFinder:
    """
    Rigid bodies of a realized direction graph, by local rules alone.

    Directions fix positions up to translation and scale wherever three rules
    apply (the body-and-pin view of Kennedy, Daniilidis, Naroditsky, and
    Taylor, IROS 2012):

    - two nodes joined by a direction form a body;
    - a node with directions to two nodes of a body, at an angle of at least the
      minimum, joins it, as a point seen from two of its cameras or a camera
      that sees two of its points;
    - two bodies that share two nodes join, since two nodes fix both the
      translation and the scale.

    A track graph has no triangles, so its bodies start from a quadrilateral of
    two cameras and two points, rigid when its four nodes are not coplanar.
    Every edge in turn seeds a body unless one already covers it: it grows by
    the second rule, takes in the bodies it reaches twice by the third, and is
    kept if it holds more than its edge. Each test involves at most four
    nodes, so its condition is bounded by the inverse sine of the minimum
    angle, far from rounding at the default, and no long chain of tests ever
    accumulates into one decision. The rules are sufficient, not necessary: a
    structure that they leave in several bodies may still be rigid as a whole,
    which a numerical test of the bodies then decides.

    Parameters
    ----------
    minimum_angle : float, default 1e-8
        Smallest angle in radians between two directions at a node, or between
        a direction and the plane of the other two in a quadrilateral, for them
        to fix it: a test of a few nodes whose rounding errors, near 1e-16,
        are amplified by at most its inverse sine. It guards against rounding,
        not noise: points whose rays spread less than
        ``minimum_spread_angle`` are left out before the rules, and the
        cameras are judged by the exact definition. Raising it to that 1
        degree hands near-collinear structure to the numerical test of the
        bodies: triangle strips of 2000 cameras, rigid at every lateral
        offset, then split into 32 components at offsets of 1e-2 and into
        1959 at 1e-3 and below, in 300 times the time, where the rules keep
        each strip whole.

    Raises
    ------
    ValueError
        If the angle is not in (0, π/2).
    """

    minimum_angle: float = 1e-8

    def __post_init__(self) -> None:
        """Validate the angle."""
        if not 0.0 < self.minimum_angle < 0.5 * math.pi:
            raise ValueError(
                f"Invalid minimum_angle: must lie in (0, π/2), got {self.minimum_angle}."
            )

    def find(
        self,
        node_count: int,
        sources: IntegerArray,
        targets: IntegerArray,
        units: Float64Array,
    ) -> RigidBodies:
        """
        Return the rigid bodies of the directions.

        Parameters
        ----------
        node_count : int
            Number of nodes.
        sources, targets : IntegerArray
            Nodes of each direction, (E,).
        units : Float64Array
            Realized unit direction from source to target of each direction,
            (E, 3), from the positions whose rigidity is sought.
        """
        sine = math.sin(self.minimum_angle)
        grower = RigidBodyGrower(node_count, sources, targets, units, sine)
        state = BodyRegistry(node_count)
        is_covered = np.zeros(len(sources), dtype=np.bool_)
        adjacency: sparse.csr_matrix | None = None
        for edge in range(len(sources)):
            if is_covered[edge]:
                continue
            seed = np.array([sources[edge], targets[edge]], dtype=np.int64)
            body, absorbed = state.grow(grower, seed)
            if len(body) == 2:
                if adjacency is None:
                    adjacency = self._adjacency(grower, node_count)
                quadrilateral = self._quadrilateral(grower, adjacency, seed, sine)
                if quadrilateral is None:
                    continue
                body, absorbed = state.grow(grower, quadrilateral)
            state.add(body, absorbed)
            slots = grower.slots(body)
            state.is_member[body] = True
            is_covered[
                grower.edges[slots[state.is_member[grower.neighbors[slots]]]]
            ] = True
            state.is_member[body] = False
        return state.bodies(is_covered)

    @staticmethod
    def _adjacency(grower: RigidBodyGrower, node_count: int) -> sparse.csr_matrix:
        # The adjacency position plus one of a direction from each node to each
        # neighbor, the first of repeated ones.
        rows = np.repeat(np.arange(node_count), np.diff(grower.offsets))
        _, first = np.unique(rows * node_count + grower.neighbors, return_index=True)
        return sparse.csr_matrix(
            (first + 1, (rows[first], grower.neighbors[first])),
            shape=(node_count, node_count),
        )

    @staticmethod
    def _quadrilateral(
        grower: RigidBodyGrower,
        adjacency: sparse.csr_matrix,
        seed: IntegerArray,
        sine: float,
    ) -> IntegerArray | None:
        # The best non-coplanar cycle a - b - w - z - a through the seed edge.
        first, second = cast("list[int]", seed.tolist())
        first_slots = grower.slots(seed[:1])
        first_slots = first_slots[np.not_equal(grower.neighbors[first_slots], second)]
        second_slots = grower.slots(seed[1:])
        second_slots = second_slots[np.not_equal(grower.neighbors[second_slots], first)]
        if len(first_slots) == 0 or len(second_slots) == 0:
            return None
        corners = grower.neighbors[first_slots]
        opposites = grower.neighbors[second_slots]
        block = sparse.coo_matrix(adjacency[opposites][:, corners])
        rows = np.asarray(block.row, dtype=np.int64)
        columns = np.asarray(block.col, dtype=np.int64)
        is_cycle = np.not_equal(opposites[rows], corners[columns])
        if not np.any(is_cycle):
            return None
        rows, columns = rows[is_cycle], columns[is_cycle]
        closing = np.asarray(block.data, dtype=np.int64)[is_cycle] - 1
        # Unique positions need the closing direction off the plane of the others.
        volumes = np.abs(
            LinearAlgebra.dot(
                grower.bearings[second_slots[rows]],
                LinearAlgebra.cross(
                    grower.bearings[first_slots[columns]], grower.bearings[closing]
                ),
            )
        )
        best = int(np.argmax(volumes))
        if volumes[best] < sine:
            return None
        return np.array(
            [first, second, opposites[rows[best]], corners[columns[best]]],
            dtype=np.int64,
        )
