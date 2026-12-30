from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import NearestRotationSolver, RotationMatrices, RotationVectors

from ..constraints import AlignmentConstraints
from ..estimator import SimilarityEstimator
from ..gauss_newton_refiner import GaussNewtonSimilarityRefiner
from ..point_correspondences import PointCorrespondences
from ..rotation_constraint import RotationConstraint
from ..scale_constraint import ScaleConstraint
from ..scale_estimator import ScaleEstimator
from ..transform import Similarity
from ..transforms import Similarities

# Spreads below this fraction of the squared magnitudes are rounding noise of centering.
_ROUNDING_SPREAD = (64.0 * float(np.finfo(np.float64).eps)) ** 2


@dataclass(frozen=True)
class ClosedFormSimilarityEstimator(SimilarityEstimator):
    """
    Weighted closed-form alignment: Umeyama's or Horn's method under constraints.

    Each pair is weighted by the largest eigenvalue of its information (see
    `PointCorrespondences.weights`), which is exact for isotropic information. The
    rest of each target is filled from the transform itself in proportion to how
    much weaker it is (see `PointCorrespondences.imputation_matrices`), all of it in
    directions the target does not measure, such as the height of a GPS fix without
    altitude or the position of a levelled benchmark, and re-solved. The first fill
    is towards the information-weighted centroid of the targets, so whatever a
    target holds in a direction it does not measure has no effect. The weighted fit
    majorizes the Mahalanobis cost, so the re-solves descend it towards the
    maximum-likelihood transform under the full information of every target, the
    fit of `MahalanobisSimilarityEstimator`: a target pulls the solution only as
    much as its information allows, and a direction measured very weakly acts like
    an unmeasured one.

    The re-solves converge only linearly, and crawl when the strong directions
    barely determine part of the transform, as heights at three points of a site do
    for its tilt: with no point measured in full, three in a thousand random scenes
    of three fixes without height and three heights without position needed more
    than a thousand cycles, one of them still 2e-2 rad off the maximum likelihood
    after a thousand and 3e-9 after ten thousand, and a small change between cycles
    said nothing about the distance left. So the re-solves, each cycle extrapolated
    by SQUAREM (Varadhan and Roland, 2008) where that lowers the cost at least as
    much as two plain cycles, only lead into the basin of the optimum, which they
    reach within a few cycles: in thousands of such scenes, Gauss-Newton after five
    cycles reached the same minimum as after two hundred. `GaussNewtonSimilarityRefiner`
    then finishes from there, converging in a few steps and judging convergence by
    the Newton decrement, the distance left in standard deviations of the estimate.
    Over ten thousand random scenes of partial, anisotropic, flat, and Earth-centred
    targets every fit converged, with Accelerate and OpenBLAS alike, and batches of
    minimal samples were solved three to seven times faster than by re-solves to
    convergence. Since the finish is the maximum likelihood, the scale estimator
    shapes only the start for such targets.

    Weak control may leave a second, far worse minimum, such as the mirrored tilt of
    a flat site with two heights, to which the single start led in about one of a
    hundred such scenes. So `solve` and `initial_transform` also finish from the
    rotations near which the others lie and keep the lowest, for anisotropic or
    partial targets and a rotation that is not fixed. `solve_batch`, for the samples
    of sample consensus, keeps to the one start.

    The free rotation comes from Rotation's weighted Wahba solver (SVD for
    Kabsch–Umeyama, quaternion for Horn), the rotation about a vertical axis from the
    angle of the weighted horizontal cross-covariance, and the scale from
    `ScaleEstimator`. Every step is batched, so thousands of minimal samples are
    solved in one call (see `solve_batch`).

    Parameters
    ----------
    scale_estimator : ScaleEstimator, default ScaleEstimator.LEAST_SQUARES
        How a free scale is estimated.
    rotation_solver : NearestRotationSolver, default NearestRotationSolver.SVD
        Decomposition that finds a free rotation.
    degeneracy_tolerance : float, default 1e-10
        Ratio of the second to the largest principal spread of the source or target
        points below which a free rotation is undetermined (collinear points), and
        ratio of horizontal to total spread below which a vertical-axis rotation is.
    imputation_iterations : int, default 10
        Largest number of accelerated cycles, three re-solves each, after filling
        the targets and before Gauss-Newton; unused when every target is isotropic.
    imputation_tolerance : float, default 1e-12
        Change of the filled targets, relative to the spread of the targets, at
        which the re-solves hand over to Gauss-Newton early.
    refinement_iterations : int, default 50
        Largest number of Gauss-Newton steps after the re-solves; with zero, the
        re-solves are only judged.
    decrement_tolerance : float, default 1e-6
        Largest Newton decrement at convergence, in standard deviations of the
        estimate (see `GaussNewtonSimilarityRefiner`).
    condition_limit : float, default 1e12
        Largest condition number of the Jacobi-equilibrated normal matrix of
        anisotropic or partial targets for which their information determines the
        transform, and for which the covariance of a fit by this estimator is
        reported (see `AlignmentResult`).

    Raises
    ------
    ValueError
        If ``degeneracy_tolerance`` is not within [0, 1), ``imputation_iterations`` or
        ``refinement_iterations`` is negative, ``imputation_tolerance`` or
        ``decrement_tolerance`` is not positive, or ``condition_limit`` is not
        greater than 1.
    """

    scale_estimator: ScaleEstimator = ScaleEstimator.LEAST_SQUARES
    rotation_solver: NearestRotationSolver = NearestRotationSolver.SVD
    degeneracy_tolerance: float = 1e-10
    imputation_iterations: int = 10
    imputation_tolerance: float = 1e-12
    refinement_iterations: int = 50
    decrement_tolerance: float = 1e-6
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 <= self.degeneracy_tolerance < 1.0:
            raise ValueError(
                f"degeneracy_tolerance must be within [0, 1), got {self.degeneracy_tolerance}"
            )
        if self.imputation_iterations < 0:
            raise ValueError(
                f"imputation_iterations must not be negative, got {self.imputation_iterations}"
            )
        if not self.imputation_tolerance > 0.0:
            raise ValueError(
                f"imputation_tolerance must be positive, got {self.imputation_tolerance}"
            )
        _ = self.refiner

    @property
    def refiner(self) -> GaussNewtonSimilarityRefiner:
        """
        Return the Gauss-Newton that finishes anisotropic and partial targets.

        Returns
        -------
        GaussNewtonSimilarityRefiner
            Refinement with ``refinement_iterations``, ``decrement_tolerance``, and
            ``condition_limit``.
        """
        return GaussNewtonSimilarityRefiner(
            self.refinement_iterations, self.decrement_tolerance, self.condition_limit
        )

    @override
    def solve(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate the transform from all pairs in closed form.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        Similarity
            The transform from source to target.

        Raises
        ------
        ValueError
            If there are too few pairs, they or their information do not determine a
            transform, or the fit of anisotropic or partial targets has not
            converged within ``refinement_iterations`` Gauss-Newton steps.
        """
        similarity, is_converged = self._solve_one(correspondences, constraints)
        if not is_converged:
            raise ValueError(
                "the fit of the anisotropic or partial targets did not converge in "
                + f"{self.refinement_iterations} Gauss-Newton steps"
            )
        return similarity

    def initial_transform(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate a start for refinement: `solve`, converged or not.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        Similarity
            The transform after the last step.

        Raises
        ------
        ValueError
            If there are too few pairs, or they or their information do not determine
            a transform.
        """
        similarity, _ = self._solve_one(correspondences, constraints)
        return similarity

    def solve_batch(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        constraints: AlignmentConstraints,
        imputation_matrices: Float64Array | None = None,
    ) -> tuple[Similarities, BoolArray, BoolArray]:
        """
        Estimate one transform per group of weighted pairs, without validation.

        Groups stop one by one as they converge, so a slow group costs nothing to
        the others; a minimal sample of sample consensus whose fit has not
        converged is still a usable hypothesis, and is reported as such.

        Parameters
        ----------
        source : Float64Array
            Source points, shape (B, M, 3).
        target : Float64Array
            Target points, shape (B, M, 3).
        weights : Float64Array
            Non-negative weights, shape (B, M).
        constraints : AlignmentConstraints
            Which transforms are allowed.
        imputation_matrices : Float64Array | None, default None
            Fraction of each target filled from the transform, per direction, such
            as `PointCorrespondences.imputation_matrices`, shape (B, M, 3, 3); with
            the weights, they define the information ``wᵢ (I − Fᵢ)`` that the
            re-solves fit. ``None`` when every target is isotropic.

        Returns
        -------
        tuple[Similarities, BoolArray, BoolArray]
            The transforms; whether each group determines its transform, shape
            (B,): its points span enough of space, and, for anisotropic or partial
            targets, its information determines every free parameter (see
            ``condition_limit``); and whether its fit converged within
            ``refinement_iterations`` Gauss-Newton steps, shape (B,), always for
            isotropic targets. Transforms of undetermined groups are unspecified but
            finite; those of unconverged ones are the last step.
        """
        if imputation_matrices is None:
            similarities, is_valid = self._solve_complete(
                source, target, weights, constraints
            )
            return similarities, is_valid, np.ones(len(weights), dtype=np.bool_)
        measured_fractions = np.eye(3) - imputation_matrices
        similarities, is_valid = self._solve_complete(
            source,
            self._started(target, weights, imputation_matrices, measured_fractions),
            weights,
            constraints,
        )
        spread = np.sqrt(
            np.mean(
                np.sum((target - np.mean(target, axis=1, keepdims=True)) ** 2, axis=2),
                axis=1,
            )
        )
        tolerance = self.imputation_tolerance * np.maximum(
            spread, np.finfo(np.float64).tiny
        )
        scales = similarities.scales.copy()
        rotations = similarities.rotations.copy()
        translations = similarities.translations.copy()
        filled = self._filled(similarities, source, target, imputation_matrices)
        is_active = np.ones(len(weights), dtype=np.bool_)
        for _ in range(self.imputation_iterations):
            active = np.flatnonzero(is_active)
            if len(active) == 0:
                break
            cycled, cycled_valid = self._accelerated_cycle(
                source[active],
                target[active],
                filled[active],
                weights[active],
                constraints,
                imputation_matrices[active],
                measured_fractions[active],
            )
            scales[active] = cycled.scales
            rotations[active] = cycled.rotations
            translations[active] = cycled.translations
            is_valid[active] = cycled_valid
            updated = self._filled(
                cycled, source[active], target[active], imputation_matrices[active]
            )
            change = np.max(np.abs(updated - filled[active]), axis=(1, 2))
            filled[active] = updated
            is_active[active] = change > tolerance[active]
        similarities, is_determined, is_converged = self.refiner.refine(
            source,
            target,
            weights[..., np.newaxis, np.newaxis] * measured_fractions,
            Similarities(scales, rotations, translations),
            constraints,
        )
        return similarities, is_valid & is_determined, is_converged

    def _solve_one(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> tuple[Similarity, bool]:
        """Return the transform of all pairs and whether its fit converged."""
        if correspondences.count < constraints.minimal_sample_size:
            raise ValueError(
                f"at least {constraints.minimal_sample_size} pairs are needed, "
                + f"got {correspondences.count}"
            )
        similarities, is_valid, is_converged = self.solve_batch(
            correspondences.source[np.newaxis],
            correspondences.target[np.newaxis],
            correspondences.weights[np.newaxis],
            constraints,
            None
            if correspondences.is_isotropic
            else correspondences.imputation_matrices[np.newaxis],
        )
        if not bool(is_valid.all()):
            raise ValueError(
                "the pairs or their information do not determine a transform"
            )
        if (
            correspondences.is_isotropic
            or constraints.rotation is RotationConstraint.FIXED
        ):
            return similarities.similarity(0), bool(is_converged.all())
        return self._lowest_minimum(
            correspondences, constraints, similarities, bool(is_converged.all())
        )

    def _lowest_minimum(
        self,
        correspondences: PointCorrespondences,
        constraints: AlignmentConstraints,
        found: Similarities,
        is_found_converged: bool,
    ) -> tuple[Similarity, bool]:
        """
        Return the lowest of the minima around a fit, and whether it converged.

        Targets without heights fix the tilt of a flat scene only up to its mirror
        image, as in weak perspective, and a few heights then make one of the two a
        far worse minimum that the start may have led to. The fit is kept unless
        another start ends measurably lower.
        """
        source, target = correspondences.source, correspondences.target
        information = correspondences.information
        weights = correspondences.weights / np.sum(correspondences.weights)
        centroid = weights @ source
        start = found.similarity(0)
        rotations = self._other_rotations(correspondences, constraints, start.rotation)
        count = len(rotations)
        scales = np.repeat(found.scales, count)
        image = start.apply(centroid[np.newaxis]).reshape(3)
        starts = Similarities(
            scales,
            rotations,
            image - scales[:, np.newaxis] * (rotations @ centroid),
        )
        shape = (count, len(source), 3)
        # A far start may try a step whose scale overflows; its line search halves it.
        with np.errstate(over="ignore", invalid="ignore"):
            refined, is_determined, is_converged = self.refiner.refine(
                np.broadcast_to(source, shape),
                np.broadcast_to(target, shape),
                np.broadcast_to(information, (*shape, 3)),
                starts,
                constraints,
            )
        candidates = [start] + [
            refined.similarity(index)
            for index in np.flatnonzero(is_determined & is_converged).tolist()
        ]
        costs = np.array(
            [
                np.sum(
                    correspondences.squared_mahalanobis(
                        candidate.apply(source) - target
                    )
                )
                for candidate in candidates
            ]
        )
        best = int(np.argmin(costs))
        if is_found_converged and not costs[best] < costs[0] * (1.0 - 1e-9) - 1e-9:
            best = 0
        return candidates[best], is_found_converged or best > 0

    @staticmethod
    def _other_rotations(
        correspondences: PointCorrespondences,
        constraints: AlignmentConstraints,
        rotation: Float64Array,
    ) -> Float64Array:
        """
        Return the rotations near which the minima besides a fit lie, (K, 3, 3).

        About a fixed axis, the fit turned by quarter turns. For a free rotation,
        the fit turned by half a turn about an axis of the information, or reflected
        along such an axis and through the plane of the source points.
        """
        if constraints.rotation is RotationConstraint.VERTICAL_AXIS:
            angles = 0.5 * np.pi * np.arange(1.0, 4.0)
            turns = RotationMatrices.from_rotation(
                RotationVectors(value=angles[:, np.newaxis] * constraints.vertical_axis)
            )
            return np.asarray(turns.value, dtype=np.float64) @ rotation
        axes = np.linalg.eigh(np.sum(correspondences.information, axis=0))[1].T
        normal = np.linalg.eigh(np.cov(correspondences.source.T, bias=True))[1][:, 0]
        outer = axes[:, :, np.newaxis] * axes[:, np.newaxis, :]
        return np.concatenate(
            [
                (2.0 * outer - np.eye(3)) @ rotation,
                (np.eye(3) - 2.0 * outer)
                @ rotation
                @ (np.eye(3) - 2.0 * np.outer(normal, normal)),
            ]
        )

    def _accelerated_cycle(
        self,
        source: Float64Array,
        target: Float64Array,
        filled: Float64Array,
        weights: Float64Array,
        constraints: AlignmentConstraints,
        imputation_matrices: Float64Array,
        measured_fractions: Float64Array,
    ) -> tuple[Similarities, BoolArray]:
        """Return the transforms after one SQUAREM cycle of re-solves."""
        once, _ = self._solve_complete(source, filled, weights, constraints)
        first = self._filled(once, source, target, imputation_matrices)
        twice, twice_valid = self._solve_complete(source, first, weights, constraints)
        second = self._filled(twice, source, target, imputation_matrices)
        step = first - filled
        curvature = second - 2.0 * first + filled
        step_norm = np.sum(step**2, axis=(1, 2))
        curvature_norm = np.sum(curvature**2, axis=(1, 2))
        is_curved = curvature_norm > 0.0
        # The SqS3 step length, at least that of two plain cycles.
        alpha = np.where(
            is_curved,
            np.minimum(
                -np.sqrt(step_norm / np.where(is_curved, curvature_norm, 1.0)), -1.0
            ),
            -1.0,
        )[:, np.newaxis, np.newaxis]
        extrapolated = filled - 2.0 * alpha * step + alpha**2 * curvature
        accelerated, accelerated_valid = self._solve_complete(
            source, extrapolated, weights, constraints
        )
        is_accelerated = self._cost(
            accelerated, source, target, weights, measured_fractions
        ) <= self._cost(twice, source, target, weights, measured_fractions)
        return Similarities(
            np.where(is_accelerated, accelerated.scales, twice.scales),
            np.where(
                is_accelerated[:, np.newaxis, np.newaxis],
                accelerated.rotations,
                twice.rotations,
            ),
            np.where(
                is_accelerated[:, np.newaxis],
                accelerated.translations,
                twice.translations,
            ),
        ), np.where(is_accelerated, accelerated_valid, twice_valid)

    @staticmethod
    def _started(
        target: Float64Array,
        weights: Float64Array,
        imputation_matrices: Float64Array,
        measured_fractions: Float64Array,
    ) -> Float64Array:
        """Fill the targets towards their information-weighted centroid."""
        information = weights[..., np.newaxis, np.newaxis] * measured_fractions
        centroids = (
            np.linalg.pinv(np.sum(information, axis=1))
            @ np.sum(information @ target[..., np.newaxis], axis=1)
        )[:, np.newaxis, :, 0]
        return (
            target
            + (imputation_matrices @ (centroids - target)[..., np.newaxis])[..., 0]
        )

    @staticmethod
    def _filled(
        similarities: Similarities,
        source: Float64Array,
        target: Float64Array,
        imputation_matrices: Float64Array,
    ) -> Float64Array:
        """Fill the targets from the transforms, in proportion to their weakness."""
        gaps = similarities.apply_each(source) - target
        return target + (imputation_matrices @ gaps[..., np.newaxis])[..., 0]

    @staticmethod
    def _cost(
        similarities: Similarities,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        measured_fractions: Float64Array,
    ) -> Float64Array:
        """Return the Mahalanobis cost ``Σ wᵢ eᵢᵀ (I − Fᵢ) eᵢ`` of each group."""
        gaps = similarities.apply_each(source) - target
        measured = (measured_fractions @ gaps[..., np.newaxis])[..., 0]
        return np.sum(weights * np.sum(gaps * measured, axis=2), axis=1)

    def _solve_complete(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[Similarities, BoolArray]:
        """Return the closed-form transform of each group of fully measured pairs."""
        total = np.sum(weights, axis=1)
        is_valid = total > 0.0
        normalized = weights / np.where(is_valid, total, 1.0)[:, np.newaxis]
        source_mean = np.sum(normalized[:, :, np.newaxis] * source, axis=1)
        target_mean = np.sum(normalized[:, :, np.newaxis] * target, axis=1)
        source_centered = source - source_mean[:, np.newaxis]
        target_centered = target - target_mean[:, np.newaxis]
        source_spread = np.sum(normalized * np.sum(source_centered**2, axis=2), axis=1)
        target_spread = np.sum(normalized * np.sum(target_centered**2, axis=2), axis=1)
        rotations, is_determined = self._rotations(
            source_centered, target_centered, normalized, is_valid, constraints
        )
        is_valid &= is_determined
        rotated = source_centered @ np.swapaxes(rotations, 1, 2)
        match constraints.scale:
            case ScaleConstraint.FIXED:
                scales = np.full(len(weights), constraints.fixed_scale)
            case ScaleConstraint.FREE:
                magnitude = np.sum(normalized * np.sum(source**2, axis=2), axis=1)
                is_spread = source_spread > _ROUNDING_SPREAD * magnitude
                is_valid &= is_spread
                spread = np.where(is_spread, source_spread, 1.0)
                match self.scale_estimator:
                    case ScaleEstimator.LEAST_SQUARES:
                        correlation = np.sum(
                            normalized * np.sum(rotated * target_centered, axis=2),
                            axis=1,
                        )
                        scales = correlation / spread
                    case ScaleEstimator.SYMMETRIC:
                        scales = np.sqrt(
                            np.where(is_spread, target_spread, 1.0) / spread
                        )
                is_positive = np.isfinite(scales) & (scales > 0.0)
                is_valid &= is_positive
                scales = np.where(is_positive, scales, 1.0)
        translations = target_mean - scales[:, np.newaxis] * (
            rotations @ source_mean[:, :, np.newaxis]
        ).reshape(-1, 3)
        return Similarities(scales, rotations, translations), is_valid

    def _rotations(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        is_valid: BoolArray,
        constraints: AlignmentConstraints,
    ) -> tuple[Float64Array, BoolArray]:
        """Return the optimal rotation of each group of centered pairs and its validity."""
        count = len(weights)
        match constraints.rotation:
            case RotationConstraint.FIXED:
                rotations = np.broadcast_to(
                    constraints.fixed_rotation, (count, 3, 3)
                ).copy()
                return rotations, np.ones(count, dtype=np.bool_)
            case RotationConstraint.VERTICAL_AXIS:
                return self._vertical_rotations(
                    source, target, weights, constraints.vertical_axis
                )
            case RotationConstraint.FREE:
                is_determined = self._is_spread_in_plane(source, weights) & (
                    self._is_spread_in_plane(target, weights)
                )
                usable = is_valid & is_determined
                safe_weights = np.where(usable[:, np.newaxis], weights, 1.0)
                aligned = RotationMatrices.align_vectors(
                    source, target, safe_weights, solver=self.rotation_solver
                )
                return np.asarray(aligned.value, dtype=np.float64), is_determined

    def _is_spread_in_plane(
        self, points: Float64Array, weights: Float64Array
    ) -> BoolArray:
        """Whether the centered points of each group span at least a plane."""
        scatter = np.swapaxes(points, 1, 2) @ (weights[:, :, np.newaxis] * points)
        eigenvalues = np.linalg.eigvalsh(scatter)
        return eigenvalues[:, 1] > self.degeneracy_tolerance * eigenvalues[:, 2]

    def _vertical_rotations(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        axis: Float64Array,
    ) -> tuple[Float64Array, BoolArray]:
        """Return the optimal rotations about a shared axis and their validity."""
        source_horizontal = source - (source @ axis)[:, :, np.newaxis] * axis
        target_horizontal = target - (target @ axis)[:, :, np.newaxis] * axis
        cosine_sum = np.sum(
            weights * np.sum(source_horizontal * target_horizontal, axis=2), axis=1
        )
        sine_sum = np.sum(
            weights * (np.cross(source_horizontal, target_horizontal) @ axis), axis=1
        )
        is_determined = np.ones(len(weights), dtype=np.bool_)
        for points, horizontal in (
            (source, source_horizontal),
            (target, target_horizontal),
        ):
            spread = np.sum(weights * np.sum(points**2, axis=2), axis=1)
            horizontal_spread = np.sum(weights * np.sum(horizontal**2, axis=2), axis=1)
            is_determined &= horizontal_spread > self.degeneracy_tolerance * spread
        is_determined &= np.hypot(cosine_sum, sine_sum) > 0.0
        angles = np.arctan2(sine_sum, cosine_sum)
        rotations = RotationMatrices.from_rotation(
            RotationVectors(value=angles[:, np.newaxis] * axis)
        )
        return np.asarray(rotations.value, dtype=np.float64), is_determined
