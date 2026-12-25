from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray


@dataclass(frozen=True)
class RigidBodies:
    """
    Groups of nodes that their directions fix relative to each other.

    A node may belong to several bodies, which then meet at it; two bodies
    never share two nodes, since two nodes fix both translation and scale and
    would join them.

    Parameters
    ----------
    offsets : IntegerArray
        Start of each body's nodes in ``nodes``, followed by their count, (B + 1,).
    nodes : IntegerArray
        Nodes of each body in turn, (M,).
    is_covered : BoolArray
        Whether both nodes of each direction lie in one body, which then
        satisfies it whatever its position and scale, (E,).

    Raises
    ------
    ValueError
        If the offsets do not partition the nodes.
    """

    offsets: IntegerArray
    nodes: IntegerArray
    is_covered: BoolArray

    def __post_init__(self) -> None:
        """Validate the offsets."""
        if (
            len(self.offsets) == 0
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.nodes)
            or np.any(np.diff(self.offsets) < 2)
        ):
            raise ValueError(
                "Invalid offsets: must partition the nodes into bodies of at least 2."
            )

    @property
    def count(self) -> int:
        """Return the number of bodies B."""
        return len(self.offsets) - 1

    @property
    def sizes(self) -> IntegerArray:
        """Return the number of nodes of each body, (B,)."""
        return np.diff(self.offsets)

    @property
    def body_indices(self) -> IntegerArray:
        """Return the body of each entry of ``nodes``, (M,)."""
        return np.repeat(np.arange(self.count), self.sizes)
