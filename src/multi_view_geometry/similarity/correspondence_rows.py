from __future__ import annotations

from typing import Final

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra
from .point_correspondences import PointCorrespondences


class CorrespondenceRows:
    """
    Layout of point pairs as the data rows of sample consensus.

    Each row holds the source point, the target point, the whitening matrix ``W`` of
    the target (row-major, with ``Wᵀ W`` its information), its scalar weight, its
    number of observations, and the fraction of it that the closed form fills from
    the transform (row-major, see `PointCorrespondences.imputation_matrices`), 26
    columns in all, so that the solver and the residual calculator
    read the same columns.
    """

    DIMENSION: Final[int] = 26

    @classmethod
    def pack(cls, correspondences: PointCorrespondences) -> Float64Array:
        """
        Lay out pairs as rows.

        Parameters
        ----------
        correspondences : PointCorrespondences
            The pairs.

        Returns
        -------
        Float64Array
            Rows with shape (N, 26).
        """
        eigenvalues, eigenvectors = np.linalg.eigh(correspondences.information)
        roots = np.sqrt(np.maximum(eigenvalues, 0.0))
        whitening = roots[:, :, np.newaxis] * np.swapaxes(eigenvectors, 1, 2)
        return np.concatenate(
            [
                correspondences.source,
                correspondences.target,
                whitening.reshape(-1, 9),
                correspondences.weights[:, np.newaxis],
                correspondences.observation_counts[:, np.newaxis].astype(np.float64),
                correspondences.imputation_matrices.reshape(-1, 9),
            ],
            axis=1,
        )

    @staticmethod
    def source(rows: Float64Array) -> Float64Array:
        """
        Return the source points of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            Source points, shape (..., 3).
        """
        return rows[..., 0:3]

    @staticmethod
    def target(rows: Float64Array) -> Float64Array:
        """
        Return the target points of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            Target points, shape (..., 3).
        """
        return rows[..., 3:6]

    @staticmethod
    def whitening(rows: Float64Array) -> Float64Array:
        """
        Return the whitening matrices of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            Matrices ``W`` with ``Wᵀ W`` the information, shape (..., 3, 3).
        """
        return rows[..., 6:15].reshape(CorrespondenceRows._matrix_shape(rows))

    @staticmethod
    def weights(rows: Float64Array) -> Float64Array:
        """
        Return the scalar weights of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            Largest eigenvalue of each information matrix, shape (...,).
        """
        return rows[..., 15]

    @staticmethod
    def observation_counts(rows: Float64Array) -> Float64Array:
        """
        Return the number of observations of each row's target.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            Rank of each information matrix as a float, shape (...,).
        """
        return rows[..., 16]

    @staticmethod
    def imputation_matrices(rows: Float64Array) -> Float64Array:
        """
        Return the fraction of each target that the closed form fills, per direction.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 26).

        Returns
        -------
        Float64Array
            ``I − Ω / λ_max(Ω)`` of each row, shape (..., 3, 3).
        """
        return rows[..., 17:26].reshape(CorrespondenceRows._matrix_shape(rows))

    @staticmethod
    def _matrix_shape(rows: Float64Array) -> tuple[int, ...]:
        """Return the shape of one 3 × 3 matrix per row."""
        return (*LinearAlgebra.leading_shape(rows, 1), 3, 3)
