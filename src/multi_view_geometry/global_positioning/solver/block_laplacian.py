from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from ...linear_algebra import LinearAlgebra
from ...linear_systems import LinearSystemSolution, LinearSystemSolver
from ..direction_graph import DirectionGraph
from .schur_pattern import SchurPattern


@dataclass(frozen=True, eq=False)
class BlockLaplacianSolver:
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
    linear_solver : LinearSystemSolver
        Solver of the reduced system, prepared for its sparsity.
    """

    graph: DirectionGraph
    pattern: SchurPattern
    linear_solver: LinearSystemSolver

    @classmethod
    def from_graph(
        cls, graph: DirectionGraph, linear_solver: LinearSystemSolver
    ) -> BlockLaplacianSolver:
        """Create the solver of a direction graph, preparing ``linear_solver`` for it."""
        pattern = SchurPattern.from_graph(graph)
        if pattern.kept_count == 0:
            return cls(graph, pattern, linear_solver)
        structure = pattern.assemble(
            np.tile(np.eye(3), (pattern.kept_count, 1, 1)),
            np.ones((len(pattern.kept_edges), 3, 3)),
            np.ones((len(pattern.first_pairs), 3, 3)),
            np.zeros(pattern.kept_count, dtype=np.bool_),
        )
        return cls(graph, pattern, linear_solver.prepared(structure, 3))

    def solve(
        self,
        blocks: Float64Array,
        shifts: Float64Array,
        right_hand_sides: Float64Array,
        is_fixed: BoolArray,
        is_inexact: bool = False,
    ) -> LinearSystemSolution:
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
        is_inexact : bool, default False
            Whether an iterative solver may stop at its forcing tolerance.

        Returns
        -------
        LinearSystemSolution
            Solution x with shape (node_count, 3), and whether the reduced solve
            converged.
        """
        graph, pattern = self.graph, self.pattern
        sources, targets = graph.sources, graph.targets
        kept_count = graph.kept_count
        diagonal = graph.accumulate(blocks)
        diagonal += shifts[:, np.newaxis, np.newaxis] * np.eye(3)
        diagonal[is_fixed] = np.eye(3)
        sides = right_hand_sides.copy()
        sides[is_fixed] = 0.0
        eliminated_inverse, _ = LinearAlgebra.symmetric_inverses(diagonal[kept_count:])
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
        reduced_sides += np.asarray(
            pattern.source_scatter @ eliminated_terms, dtype=np.float64
        )
        is_fixed_kept = is_fixed[:kept_count]
        reduced_sides[is_fixed_kept] = 0.0
        matrix = pattern.assemble(
            diagonal[:kept_count],
            -blocks[pattern.kept_edges],
            pair_blocks,
            is_fixed_kept,
        )
        kept = self.linear_solver.solve(
            matrix, reduced_sides.reshape(-1, 1), is_inexact
        )
        kept_solution = kept.values.reshape(kept_count, 3)
        kept_solution[is_fixed_kept] = 0.0
        eliminated_right = eliminated_sides.copy()
        kept_terms = LinearAlgebra.einsum(
            "eij,ej->ei", blocks[edges], kept_solution[sources[edges]]
        )
        eliminated_right += np.asarray(
            pattern.target_scatter @ kept_terms, dtype=np.float64
        )
        eliminated_solution = LinearAlgebra.einsum(
            "nij,nj->ni", eliminated_inverse, eliminated_right
        )
        eliminated_solution[is_fixed[kept_count:]] = 0.0
        return LinearSystemSolution(
            np.concatenate([kept_solution, eliminated_solution]),
            kept.is_converged,
            kept.iterations,
        )
