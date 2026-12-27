from __future__ import annotations

from typing import cast

import numpy as np
from array_type import BoolArray, IntegerArray

from .rigid_bodies import RigidBodies
from .rigid_body_grower import RigidBodyGrower


class BodyRegistry:
    """
    The rigid bodies found so far, merged by union-find, with a scratch membership.

    Parameters
    ----------
    node_count : int
        Number of nodes.
    """

    def __init__(self, node_count: int) -> None:
        """Start without bodies."""
        self.is_member: BoolArray = np.zeros(node_count, dtype=np.bool_)
        self.node_bodies: dict[int, list[int]] = {}
        self.parents: list[int] = []
        self.members: list[IntegerArray] = []

    def root(self, body: int) -> int:
        """Return the body that a body was merged into, compressing the path."""
        parents = self.parents
        root = body
        while parents[root] != root:
            root = parents[root]
        while parents[body] != root:
            parents[body], body = root, parents[body]
        return root

    def grow(
        self, grower: RigidBodyGrower, seed: IntegerArray
    ) -> tuple[IntegerArray, list[int]]:
        """Grow a body from the seed and return it with the bodies it took in."""
        is_member = self.is_member
        is_member[seed] = True
        hits: dict[int, int] = {}
        absorbed: list[int] = []
        parts = [seed]
        frontier = seed
        while len(frontier):
            pending = frontier
            reached = [frontier]
            while len(pending):
                pending = self._absorbed(pending, hits, absorbed)
                reached.append(pending)
                parts.append(pending)
            frontier = grower.step(is_member, np.concatenate(reached))
            parts.append(frontier)
        grower.reset()
        body = np.concatenate(parts)
        is_member[body] = False
        return (body, absorbed)

    def _absorbed(
        self, nodes: IntegerArray, hits: dict[int, int], absorbed: list[int]
    ) -> IntegerArray:
        # Count the new nodes in each existing body, and return the nodes of the
        # bodies reached twice that are not members yet.
        extra: list[IntegerArray] = []
        node_bodies = self.node_bodies
        for node in cast("list[int]", nodes.tolist()):
            bodies = node_bodies.get(node)
            if bodies is None:
                continue
            for root in {self.root(body) for body in bodies}:
                count = hits.get(root, 0) + 1
                hits[root] = count
                if count == 2:
                    absorbed.append(root)
                    members = self.members[root]
                    new = members[~self.is_member[members]]
                    self.is_member[new] = True
                    extra.append(new)
        if not extra:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(extra)

    def add(self, body: IntegerArray, absorbed: list[int]) -> None:
        """Record a grown body, the root of the bodies it took in."""
        index = len(self.members)
        self.parents.append(index)
        self.members.append(body)
        is_old = self.is_member
        for root in absorbed:
            self.parents[root] = index
            is_old[self.members[root]] = True
        node_bodies = self.node_bodies
        for node in cast("list[int]", body[~is_old[body]].tolist()):
            node_bodies.setdefault(node, []).append(index)
        for root in absorbed:
            is_old[self.members[root]] = False

    def bodies(self, is_covered: BoolArray) -> RigidBodies:
        """Return the bodies not merged into others."""
        roots = [index for index, parent in enumerate(self.parents) if parent == index]
        members = [self.members[root] for root in roots]
        sizes = np.array([len(nodes) for nodes in members], dtype=np.int64)
        return RigidBodies(
            offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
            nodes=(np.concatenate(members) if members else np.zeros(0, dtype=np.int64)),
            is_covered=is_covered,
        )
