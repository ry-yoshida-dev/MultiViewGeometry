from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from .constraints import AlignmentConstraints
from .linearization import SimilarityLinearization
from .point_correspondences import PointCorrespondences
from .transform import Similarity


@dataclass(frozen=True, eq=False)
class AlignmentResult:
    """
    A fitted similarity transform and how well each pair agrees with it.

    Parameters
    ----------
    similarity : Similarity
        The transform from source to target.
    is_inlier : BoolArray
        Whether each pair was used for the fit, shape (N,).
    errors : Float64Array
        Transformed source minus target of each pair, shape (N, 3).
    normalized_errors : Float64Array
        Mahalanobis length of each error under its target's information, shape (N,).
    observation_count : int
        Number of independent observations of the inliers: the rank of each
        information matrix summed, so a fix without a height counts two.
    constraints : AlignmentConstraints
        Which transforms were allowed, and so which P parameters were estimated.
    covariance : Float64Array | None
        Covariance of the free parameters implied by the information alone, shape
        (P, P), in the order of `SimilarityLinearization`: rotation increment on
        the left, logarithmic scale, translation, with the translation taken as the
        transformed `reference_point`, so rotation and scale turn about it.
        ``None`` when the information does not determine them. Multiply by
        `variance_factor` for the covariance that the residuals support.
    reference_point : Float64Array
        Source point whose image the translation of ``covariance`` is: the mean of
        the inlier source points, so Earth-centred coordinates of a small site lose
        no precision, shape (3,).
    """

    similarity: Similarity
    is_inlier: BoolArray
    errors: Float64Array
    normalized_errors: Float64Array
    observation_count: int
    constraints: AlignmentConstraints
    covariance: Float64Array | None
    reference_point: Float64Array

    @classmethod
    def from_fit(
        cls,
        similarity: Similarity,
        correspondences: PointCorrespondences,
        is_inlier: BoolArray,
        constraints: AlignmentConstraints,
        condition_limit: float = 1e12,
    ) -> AlignmentResult:
        """
        Measure the errors of every pair and the precision of a fitted transform.

        Parameters
        ----------
        similarity : Similarity
            The transform from source to target.
        correspondences : PointCorrespondences
            The pairs.
        is_inlier : BoolArray
            Whether each pair was used for the fit, shape (N,).
        constraints : AlignmentConstraints
            Which parameters were estimated.
        condition_limit : float, default 1e12
            Largest condition number of the equilibrated normal matrix for which the
            covariance is reported; pass the limit of the estimator that accepted the
            fit.

        Returns
        -------
        AlignmentResult
            The transform, the error of every pair, and the precision.
        """
        errors = similarity.apply(correspondences.source) - correspondences.target
        inliers = correspondences.subset(is_inlier)
        reference_point = np.sum(inliers.source, axis=0) / max(inliers.count, 1)
        linearization = SimilarityLinearization.at(
            inliers.source - reference_point,
            inliers.target,
            inliers.information,
            similarity.rotation,
            similarity.scale,
            similarity.apply(reference_point[np.newaxis]).reshape(3),
            constraints,
        )
        return cls(
            similarity=similarity,
            is_inlier=is_inlier,
            errors=errors,
            normalized_errors=np.sqrt(correspondences.squared_mahalanobis(errors)),
            observation_count=int(np.sum(inliers.observation_counts)),
            constraints=constraints,
            covariance=linearization.covariance(condition_limit),
            reference_point=reference_point,
        )

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return the number of estimated parameters.

        Returns
        -------
        int
            P, the free parameters of ``constraints``.
        """
        return self.constraints.degrees_of_freedom

    @property
    def redundancy(self) -> int:
        """
        Return the number of observations beyond those the parameters need.

        Returns
        -------
        int
            ``observation_count`` minus the number of free parameters.
        """
        return self.observation_count - self.degrees_of_freedom

    @property
    def variance_factor(self) -> float:
        """
        Return the a posteriori variance factor of the fit.

        Near 1 when the stated accuracy of the targets matches the residuals;
        above 1 when they were optimistic.

        Returns
        -------
        float
            Sum of the squared normalized errors of the inliers over the
            redundancy, NaN without redundancy.
        """
        if self.redundancy <= 0:
            return math.nan
        squared = self.normalized_errors**2 @ self.is_inlier.astype(np.float64)
        return float(squared) / self.redundancy

    @property
    def inlier_count(self) -> int:
        """
        Return the number of pairs used for the fit.

        Returns
        -------
        int
            Count of ``True`` in ``is_inlier``.
        """
        return int(np.count_nonzero(self.is_inlier))

    @property
    def root_mean_square_error(self) -> float:
        """
        Return the root mean square length of the errors of the inliers.

        Returns
        -------
        float
            The error in target units.
        """
        squared = np.sum(self.errors**2, axis=1) @ self.is_inlier.astype(np.float64)
        return float(np.sqrt(squared / self.inlier_count))

    def point_covariances(self, points: Float64Array) -> Float64Array | None:
        """
        Return the covariance of transformed points that the fit implies.

        The covariance of the parameters is propagated through the transform of
        each point, so points far from the pairs, where an error of rotation or
        scale is amplified, come out less precise.

        Parameters
        ----------
        points : Float64Array
            Source points, shape (M, 3).

        Returns
        -------
        Float64Array | None
            Covariances of the transformed points implied by the information alone,
            shape (M, 3, 3), or ``None`` when ``covariance`` is. Multiply by
            `variance_factor` for those the residuals support.

        Raises
        ------
        ValueError
            If ``points`` is not of shape (M, 3).
        """
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (M, 3), got {points.shape}")
        if self.covariance is None:
            return None
        jacobians = SimilarityLinearization.jacobians_at(
            self.similarity.scale
            * (points - self.reference_point)
            @ self.similarity.rotation.T,
            self.constraints,
        )
        return jacobians @ self.covariance @ np.swapaxes(jacobians, 1, 2)
