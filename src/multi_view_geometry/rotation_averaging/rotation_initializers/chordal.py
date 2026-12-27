from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array, IntegerArray
from rotation import SpecialOrthogonalAlgebra

from ...linear_systems import AutomaticLinearSystemSolver, LinearSystemSolver
from ..relative_rotations import RelativeRotations
from ..rotation_initializer import RotationInitializer

_BLOCK = np.arange(3)


@dataclass(frozen=True)
class ChordalRotationInitializer(RotationInitializer):
    """
    Linear chordal relaxation: least squares over all 3 x 3 matrices, then projection.

    Minimizes ``Σ w_ij |R_j − R_ij R_i|_F²`` over unconstrained matrices with each
    component's smallest camera fixed to the identity, which is linear: the
    columns of all matrices solve one sparse system, the connection Laplacian
    with blocks ``Σ w I`` on the diagonal and ``−w R_ij`` off it, for three
    right-hand sides. Each solution is then projected to the closest rotation.
    This gauge-fixed least-squares form of the chordal relaxation is not the
    gauge-free solution of Martinec and Pajdla (2007), which takes the three
    eigenvectors of the connection Laplacian with the smallest eigenvalues;
    both are exact for exact measurements. Every measurement contributes, so a
    few outliers only perturb the result, where a spanning tree passes them on
    to whole subtrees.

    Parameters
    ----------
    is_weighted : bool, default False
        Whether the measurement weights scale the squared residuals; otherwise
        every measurement counts once.
    linear_solver : LinearSystemSolver, default AutomaticLinearSystemSolver()
        Solver of the 3N x 3N system.
    """

    is_weighted: bool = False
    linear_solver: LinearSystemSolver = field(
        default_factory=AutomaticLinearSystemSolver
    )

    @override
    def initialize(self, relative: RelativeRotations) -> Float64Array:
        graph = relative.graph
        count = relative.camera_count
        rotations = np.full((count, 3, 3), np.nan)
        roots = graph.component_roots
        rotations[roots] = np.eye(3)
        is_free = graph.degrees > 0
        is_free[roots] = False
        free = np.flatnonzero(is_free)
        if len(free) == 0:
            return rotations
        weights = relative.edge_weights if self.is_weighted else np.ones(graph.count)
        matrix = self._normal_matrix(relative, weights)
        indices = self._block_indices(free)
        fixed = self._block_indices(roots)
        # The free columns solve H_FF X_F = -H_FR X_R with identity blocks X_R.
        free_matrix = sparse.csr_array(matrix[indices][:, indices])
        right_hand_sides = -(
            matrix[indices][:, fixed] @ np.tile(np.eye(3), (len(roots), 1))
        )
        solutions = self.linear_solver.solve(
            free_matrix, np.asarray(right_hand_sides, dtype=np.float64)
        ).values
        rotations[free] = SpecialOrthogonalAlgebra.project_by_svd(
            solutions.reshape(len(free), 3, 3)
        )
        return rotations

    @staticmethod
    def _normal_matrix(
        relative: RelativeRotations, weights: Float64Array
    ) -> sparse.csr_array:
        # Residual R_j[:, k] − R_ij R_i[:, k] of each column k: blocks w I at (i, i)
        # and (j, j), −w R_ij at (j, i) and −w R_ij^T at (i, j).
        count = relative.camera_count
        first, second = relative.pairs[:, 0], relative.pairs[:, 1]
        degrees = np.bincount(first, weights, count) + np.bincount(
            second, weights, count
        )
        blocks = -weights[:, np.newaxis, np.newaxis] * relative.matrices
        rows = 3 * second[:, np.newaxis, np.newaxis] + _BLOCK[:, np.newaxis]
        columns = 3 * first[:, np.newaxis, np.newaxis] + _BLOCK[np.newaxis, :]
        rows, columns = np.broadcast_arrays(rows, columns)
        diagonal = np.arange(3 * count)
        return sparse.csr_array(
            (
                np.concatenate([np.repeat(degrees, 3), blocks.ravel(), blocks.ravel()]),
                (
                    np.concatenate([diagonal, rows.ravel(), columns.ravel()]),
                    np.concatenate([diagonal, columns.ravel(), rows.ravel()]),
                ),
            ),
            shape=(3 * count, 3 * count),
        )

    @staticmethod
    def _block_indices(nodes: IntegerArray) -> IntegerArray:
        return (3 * nodes[:, np.newaxis] + _BLOCK).ravel()
