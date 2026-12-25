from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, Float64Array, IndexArray

# Eigenvalues below this fraction of the largest are rounding noise of rotating a
# singular information matrix.
RANK_TOLERANCE = 1e-12


@dataclass(frozen=True, eq=False)
class PointCorrespondences:
    """
    Pairs of a source point and the measured target point it should map onto.

    The target points carry the accuracy of their measurement as information
    matrices (inverse covariances), so anisotropic and partial measurements, such as
    GPS with a weaker height or no height at all, are weighted correctly. Source
    points, such as reconstructed camera centers, are taken as exact.

    Parameters
    ----------
    source : Float64Array
        Source points, shape (N, 3).
    target : Float64Array
        Target points, shape (N, 3).
    information : Float64Array
        Symmetric positive semi-definite information matrices of the targets, shape
        (N, 3, 3).

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite, or an information matrix is not
        symmetric positive semi-definite.
    """

    source: Float64Array
    target: Float64Array
    information: Float64Array

    def __post_init__(self) -> None:
        """Validate the points and their information, and store read-only copies."""
        source = np.array(self.source, dtype=np.float64)
        target = np.array(self.target, dtype=np.float64)
        information = np.array(self.information, dtype=np.float64)
        if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape:
            raise ValueError(
                "source and target must have the same shape (N, 3), "
                + f"got {source.shape} and {target.shape}"
            )
        if information.shape != (len(source), 3, 3):
            raise ValueError(
                f"information must have shape ({len(source)}, 3, 3), "
                + f"got {information.shape}"
            )
        if not (
            np.all(np.isfinite(source))
            and np.all(np.isfinite(target))
            and np.all(np.isfinite(information))
        ):
            raise ValueError("source, target, and information must be finite")
        if not np.allclose(
            information, np.swapaxes(information, 1, 2), rtol=1e-9, atol=0.0
        ):
            raise ValueError("information matrices must be symmetric")
        information = 0.5 * (information + np.swapaxes(information, 1, 2))
        if len(information) > 0:
            eigenvalues = np.linalg.eigvalsh(information)
            scale = np.max(np.abs(eigenvalues), axis=1)
            if np.any(eigenvalues[:, 0] < -RANK_TOLERANCE * scale):
                raise ValueError("information matrices must be positive semi-definite")
        for array in (source, target, information):
            array.setflags(write=False)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "information", information)

    @classmethod
    def unweighted(
        cls, source: npt.ArrayLike, target: npt.ArrayLike
    ) -> PointCorrespondences:
        """
        Pair points whose targets are equally accurate in every direction.

        Parameters
        ----------
        source : array_like
            Source points, shape (N, 3).
        target : array_like
            Target points, shape (N, 3).

        Returns
        -------
        PointCorrespondences
            Pairs with identity information.
        """
        targets = np.asarray(target, dtype=np.float64)
        count = len(targets) if targets.ndim == 2 else 0
        return cls(
            np.asarray(source, dtype=np.float64),
            targets,
            np.broadcast_to(np.eye(3), (count, 3, 3)).copy(),
        )

    @classmethod
    def with_standard_deviations(
        cls,
        source: npt.ArrayLike,
        target: npt.ArrayLike,
        standard_deviations: npt.ArrayLike,
    ) -> PointCorrespondences:
        """
        Pair points whose targets have isotropic or per-axis standard deviations.

        Parameters
        ----------
        source : array_like
            Source points, shape (N, 3).
        target : array_like
            Target points, shape (N, 3).
        standard_deviations : array_like
            Positive standard deviations, shape (N,) for isotropic or (N, 3) per axis
            of the target frame; ``inf`` for an unmeasured axis.

        Returns
        -------
        PointCorrespondences
            Pairs with diagonal information.

        Raises
        ------
        ValueError
            If the standard deviations are misshapen or not positive.
        """
        targets = np.asarray(target, dtype=np.float64)
        deviations = np.asarray(standard_deviations, dtype=np.float64)
        if deviations.ndim == 1:
            deviations = np.repeat(deviations[:, np.newaxis], 3, axis=1)
        if deviations.shape != targets.shape:
            raise ValueError(
                f"standard_deviations must have shape (N,) or {targets.shape}, "
                + f"got {np.shape(standard_deviations)}"
            )
        if np.any(np.isnan(deviations)) or not np.all(deviations > 0.0):
            raise ValueError("standard_deviations must be positive")
        information = np.zeros((len(targets), 3, 3))
        diagonal = np.arange(3)
        information[:, diagonal, diagonal] = 1.0 / deviations**2
        return cls(np.asarray(source, dtype=np.float64), targets, information)

    @classmethod
    def concatenate(cls, parts: Sequence[PointCorrespondences]) -> PointCorrespondences:
        """
        Join sets of pairs into one, such as control points and camera GPS fixes.

        Parameters
        ----------
        parts : Sequence[PointCorrespondences]
            Pairs in the same source and target frames.

        Returns
        -------
        PointCorrespondences
            All pairs, in the order of ``parts``.
        """
        return cls(
            np.concatenate([np.zeros((0, 3))] + [part.source for part in parts]),
            np.concatenate([np.zeros((0, 3))] + [part.target for part in parts]),
            np.concatenate(
                [np.zeros((0, 3, 3))] + [part.information for part in parts]
            ),
        )

    @property
    def count(self) -> int:
        """
        Return the number of pairs.

        Returns
        -------
        int
            N.
        """
        return len(self.source)

    @cached_property
    def _eigen(self) -> tuple[Float64Array, Float64Array]:
        """Return the eigenvalues, clipped at zero, and eigenvectors of the information."""
        eigenvalues, eigenvectors = np.linalg.eigh(self.information)
        return np.maximum(eigenvalues, 0.0), eigenvectors

    @cached_property
    def is_measured_direction(self) -> BoolArray:
        """
        Return which eigendirections of each information matrix carry information.

        Returns
        -------
        BoolArray
            ``True`` for eigenvalues above the rank tolerance of their matrix, shape
            (N, 3), in the order of ascending eigenvalues.
        """
        eigenvalues, _ = self._eigen
        return eigenvalues > RANK_TOLERANCE * eigenvalues[:, -1:]

    @cached_property
    def observation_counts(self) -> IndexArray:
        """
        Return the number of independent observations of each target.

        Returns
        -------
        IndexArray
            Rank of each information matrix, 3 for a full measurement, 2 for a GPS fix
            without a height, 1 for a levelled height alone, shape (N,).
        """
        return np.sum(self.is_measured_direction, axis=1, dtype=np.intp)

    @cached_property
    def weights(self) -> Float64Array:
        """
        Return a scalar weight per pair: its mean information over measured directions.

        It is exact for information that is isotropic within the measured directions,
        such as a full isotropic measurement or a fix with equal east and north
        accuracy and no height; the closed-form estimator fills the unmeasured
        directions of a target from the current transform (see
        `unmeasured_projectors`), so they need no weight.

        Returns
        -------
        Float64Array
            ``trace(Ω) / rank(Ω)``, zero for a pair without information, shape (N,).
        """
        eigenvalues, _ = self._eigen
        total = np.sum(np.where(self.is_measured_direction, eigenvalues, 0.0), axis=1)
        return np.asarray(
            total / np.maximum(self.observation_counts, 1), dtype=np.float64
        )

    @cached_property
    def unmeasured_projectors(self) -> Float64Array:
        """
        Return the projector of each target onto the directions it does not measure.

        Returns
        -------
        Float64Array
            Orthogonal projectors onto the null space of each information matrix, zero
            for a full measurement, shape (N, 3, 3).
        """
        _, eigenvectors = self._eigen
        unmeasured = (
            eigenvectors * np.logical_not(self.is_measured_direction)[:, np.newaxis, :]
        )
        return unmeasured @ np.swapaxes(eigenvectors, 1, 2)

    @property
    def is_complete(self) -> bool:
        """
        Whether every target is measured in every direction.

        Returns
        -------
        bool
            ``True`` when every information matrix has full rank.
        """
        return bool(np.all(np.equal(self.observation_counts, 3)))

    def squared_mahalanobis(self, errors: Float64Array) -> Float64Array:
        """
        Return the squared Mahalanobis length of an error of each pair.

        Parameters
        ----------
        errors : Float64Array
            One error per pair in target units, shape (N, 3).

        Returns
        -------
        Float64Array
            ``eᵢᵀ Ωᵢ eᵢ``, non-negative, shape (N,).

        Raises
        ------
        ValueError
            If ``errors`` does not have shape (N, 3).
        """
        if errors.shape != (self.count, 3):
            raise ValueError(
                f"errors must have shape ({self.count}, 3), got {errors.shape}"
            )
        squared = np.sum(
            errors * (self.information @ errors[:, :, np.newaxis])[:, :, 0], axis=1
        )
        return np.maximum(squared, 0.0)

    def subset(self, indices: IndexArray | BoolArray) -> PointCorrespondences:
        """
        Return some of the pairs.

        Parameters
        ----------
        indices : IndexArray | BoolArray
            Indices or a boolean mask into the pairs.

        Returns
        -------
        PointCorrespondences
            The selected pairs.
        """
        return PointCorrespondences(
            self.source[indices], self.target[indices], self.information[indices]
        )
