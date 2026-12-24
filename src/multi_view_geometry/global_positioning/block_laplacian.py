from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ..linear_algebra import LinearAlgebra
from ..linear_solver import LinearSolver
from .direction_graph import DirectionGraph
from .schur_pattern import SchurPattern


@dataclass(frozen=True, eq=False)
class BlockLaplacian:
    """
    Solves of a matrix-weighted graph Laplacian over node positions, eliminating nodes.

    Each measurement couples its two nodes by a symmetric 3 x 3 block M: the
    matrix has ``M`` on both diagonals and ``−M`` between them. The 3 x 3
    diagonal blocks of the eliminated nodes are inverted in closed form, which
    leaves the reduced system over the kept nodes (the Schur complement
    ``S = U − Σ M V⁻¹ M``), solved by the linear solver.

    Parameters
    ----------
    graph : DirectionGraph
        The measurements.
    pattern : SchurPattern
        Block sparsity of the reduced system.
    linear_solver : LinearSolver
        Solver of the reduced system.
    """

    graph: DirectionGraph
    pattern: SchurPattern
    linear_solver: LinearSolver

    @classmethod
    def from_graph(
        cls, graph: DirectionGraph, linear_solver: LinearSolver
    ) -> BlockLaplacian:
        """Create the solver of a direction graph."""
        return cls(graph, SchurPattern.from_graph(graph), linear_solver)

    def solve(
        self,
        blocks: Float64Array,
        shifts: Float64Array,
        right_hand_sides: Float64Array,
        is_fixed: BoolArray,
    ) -> Float64Array:
        """
        Solve ``(L + diag(shifts) ⊗ I) x = b`` with the fixed nodes held at zero.

        Parameters
        ----------
        blocks : Float64Array
            Block M of each measurement, (E, 3, 3).
        shifts : Float64Array
            Multiple of the identity added to each node's diagonal block,
            (node_count,).
        right_hand_sides : Float64Array
            Right-hand side b at each node, (node_count, 3).
        is_fixed : BoolArray
            Whether each node is held at zero, (node_count,).

        Returns
        -------
        Float64Array
            Solution x with shape (node_count, 3).
        """
        graph, pattern = self.graph, self.pattern
        sources, targets = graph.sources, graph.targets
        kept_count = graph.kept_count
        diagonal = np.zeros((graph.node_count, 3, 3))
        np.add.at(diagonal, sources, blocks)
        np.add.at(diagonal, targets, blocks)
        diagonal += shifts[:, np.newaxis, np.newaxis] * np.eye(3)
        diagonal[is_fixed] = np.eye(3)
        sides = right_hand_sides.copy()
        sides[is_fixed] = 0.0
        eliminated_inverse = np.linalg.inv(diagonal[kept_count:])
        edges = pattern.eliminated_edges
        local = targets[edges] - kept_count
        products = blocks[edges] @ eliminated_inverse[local]
        pair_blocks = -(
            products[pattern.first_pairs] @ blocks[edges[pattern.second_pairs]]
        )
        reduced_sides = sides[:kept_count].copy()
        eliminated_sides = sides[kept_count:]
        eliminated_terms = LinearAlgebra.einsum(
            "eij,ej->ei", products, eliminated_sides[local]
        )
        np.add.at(reduced_sides, sources[edges], eliminated_terms)
        is_fixed_kept = is_fixed[:kept_count]
        reduced_sides[is_fixed_kept] = 0.0
        matrix = pattern.assemble(
            diagonal[:kept_count],
            -blocks[pattern.kept_edges],
            pair_blocks,
            is_fixed_kept,
        )
        kept = self.linear_solver.solve(matrix, reduced_sides.reshape(-1, 1))
        kept_solution = kept.reshape(kept_count, 3)
        kept_solution[is_fixed_kept] = 0.0
        eliminated_right = eliminated_sides.copy()
        kept_terms = LinearAlgebra.einsum(
            "eij,ej->ei", blocks[edges], kept_solution[sources[edges]]
        )
        np.add.at(eliminated_right, local, kept_terms)
        eliminated_solution = LinearAlgebra.einsum(
            "nij,nj->ni", eliminated_inverse, eliminated_right
        )
        eliminated_solution[is_fixed[kept_count:]] = 0.0
        return np.concatenate([kept_solution, eliminated_solution])
