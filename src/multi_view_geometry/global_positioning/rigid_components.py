from __future__ import annotations

from dataclasses import dataclass

from array_type import IntegerArray


@dataclass(frozen=True)
class RigidComponents:
    """
    The parallel rigid component of each kept node.

    Parameters
    ----------
    labels : IntegerArray
        Component of each kept node, numbered 0, 1, ... in the order of their
        smallest node, -1 for nodes without usable measurements, (K,).
    is_exact : bool
        Whether the components are the parallel rigid components; if not, the
        rigid bodies were too many for the numerical test and each is a
        component of its own, so that rigid groups may be split but flexible
        ones are never joined.
    """

    labels: IntegerArray
    is_exact: bool
