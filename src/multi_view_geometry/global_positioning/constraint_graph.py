from __future__ import annotations

from dataclasses import dataclass

from array_type import IntegerArray

from .direction_graph import DirectionGraph


@dataclass(frozen=True, eq=False)
class ConstraintGraph:
    """
    The direction graph of a positioning problem, with where each input went.

    The cameras are the kept nodes ``0 .. N − 1``; the points that take part are
    eliminated nodes after them.

    Parameters
    ----------
    graph : DirectionGraph
        The measurements the solver minimizes over.
    point_nodes : IntegerArray
        Node of each point, -1 for points left out, (P,).
    observation_edges : IntegerArray
        Measurement of each observation, -1 for observations left out, (O,).
    direction_edges : IntegerArray
        Measurement of each relative direction, -1 for directions left out,
        (D,); empty without directions.
    """

    graph: DirectionGraph
    point_nodes: IntegerArray
    observation_edges: IntegerArray
    direction_edges: IntegerArray
