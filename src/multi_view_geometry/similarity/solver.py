from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from sample_consensus import Solver

from .constraints import AlignmentConstraints
from .correspondence_rows import CorrespondenceRows
from .estimators.closed_form import ClosedFormSimilarityEstimator
from .point_correspondences import PointCorrespondences
from .rotation_constraint import RotationConstraint
from .transform import Similarity
from .transforms import Similarities


@dataclass(frozen=True)
class SimilaritySolver(Solver[PointCorrespondences, Similarity]):
    """
    Similarity transforms from minimal samples and weighted pairs, for sample consensus.

    Minimal samples and weighted refits are both solved by the batched closed form,
    so a batch of hypotheses costs a handful of array operations, each target
    contributing as its information allows. Samples whose targets measure fewer
    components than the transform has parameters, or whose points are too close to
    collinear (free rotation) or to a vertical line (rotation about the vertical
    axis), relative to their size, are screened out before solving; samples whose
    information still leaves the transform free, such as heights alone, give no
    hypothesis.

    Parameters
    ----------
    constraints : AlignmentConstraints, default AlignmentConstraints()
        Which transforms are allowed; they set the minimal sample size.
    closed_form : ClosedFormSimilarityEstimator, default ClosedFormSimilarityEstimator()
        The batched closed-form solver.
    screening_tolerance : float, default 1e-6
        Ratio of the second to the largest principal spread of a free-rotation sample,
        or of horizontal to total spread of a vertical-axis sample, below which the
        sample is rejected.

    Raises
    ------
    ValueError
        If ``screening_tolerance`` is not within [0, 1).
    """

    constraints: AlignmentConstraints = field(default_factory=AlignmentConstraints)
    closed_form: ClosedFormSimilarityEstimator = field(
        default_factory=ClosedFormSimilarityEstimator
    )
    screening_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the tolerance."""
        if not 0.0 <= self.screening_tolerance < 1.0:
            raise ValueError(
                f"screening_tolerance must be within [0, 1), got {self.screening_tolerance}"
            )

    @property
    @override
    def sample_size(self) -> int:
        """
        Return the number of pairs in a minimal sample.

        Returns
        -------
        int
            The minimal sample size of the constraints.
        """
        return self.constraints.minimal_sample_size

    @property
    @override
    def data_dimension(self) -> int:
        """
        Return the number of columns of a row.

        Returns
        -------
        int
            26.
        """
        return CorrespondenceRows.DIMENSION

    @override
    def to_rows(self, data: PointCorrespondences) -> Float64Array:
        """
        Lay out pairs as rows.

        Parameters
        ----------
        data : PointCorrespondences
            The pairs.

        Returns
        -------
        Float64Array
            Rows with shape (N, 26).
        """
        return CorrespondenceRows.pack(data)

    @override
    def screen_samples(self, samples: Float64Array) -> BoolArray:
        """
        Reject samples whose geometry does not determine a transform.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples, shape (B, m, 26).

        Returns
        -------
        BoolArray
            ``True`` for samples worth solving, shape (B,).
        """
        is_accepted = np.sum(
            CorrespondenceRows.observation_counts(samples), axis=1
        ) >= float(self.constraints.degrees_of_freedom)
        for points in (
            CorrespondenceRows.source(samples),
            CorrespondenceRows.target(samples),
        ):
            centered = points - np.mean(points, axis=1, keepdims=True)
            match self.constraints.rotation:
                case RotationConstraint.FREE:
                    singular_values = np.linalg.svd(centered, compute_uv=False)
                    is_accepted &= (
                        singular_values[:, 1]
                        > self.screening_tolerance * singular_values[:, 0]
                    )
                case RotationConstraint.VERTICAL_AXIS:
                    axis = self.constraints.vertical_axis
                    horizontal = centered - (centered @ axis)[:, :, np.newaxis] * axis
                    is_accepted &= np.linalg.norm(horizontal, axis=(1, 2)) > (
                        self.screening_tolerance * np.linalg.norm(centered, axis=(1, 2))
                    )
                case RotationConstraint.FIXED:
                    pass
        return is_accepted

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Compute the transform of each minimal sample.

        Parameters
        ----------
        samples : Float64Array
            Minimal samples, shape (B, m, 26).

        Returns
        -------
        Float64Array
            Transforms of the samples that determine one, shape (K, 13).
        """
        similarities, is_valid, _ = self.closed_form.solve_batch(
            CorrespondenceRows.source(samples),
            CorrespondenceRows.target(samples),
            CorrespondenceRows.weights(samples),
            self.constraints,
            self._imputation_matrices(samples),
        )
        return similarities.parameters[is_valid]

    @override
    def solve_weighted(
        self,
        rows: Float64Array,
        weights: Float64Array,
        initial: Float64Array | None = None,
    ) -> Float64Array | None:
        """
        Compute one transform from weighted pairs in closed form.

        Parameters
        ----------
        rows : Float64Array
            Pairs, shape (N, 26).
        weights : Float64Array
            Positive weight of each pair, shape (N,), multiplied by its own weight.
        initial : Float64Array | None, default None
            Unused: the closed form needs no start.

        Returns
        -------
        Float64Array | None
            Parameters of the transform, shape (13,), or ``None`` when the pairs do
            not determine one.
        """
        if len(rows) < self.sample_size:
            return None
        similarities, is_valid, _ = self.closed_form.solve_batch(
            CorrespondenceRows.source(rows)[np.newaxis],
            CorrespondenceRows.target(rows)[np.newaxis],
            (weights * CorrespondenceRows.weights(rows))[np.newaxis],
            self.constraints,
            self._imputation_matrices(rows[np.newaxis]),
        )
        if not bool(is_valid.all()):
            return None
        return similarities.parameters.reshape(-1)

    @override
    def to_model(self, parameters: Float64Array) -> Similarity:
        """
        Wrap parameters in a transform.

        Parameters
        ----------
        parameters : Float64Array
            Parameters of one transform, shape (13,).

        Returns
        -------
        Similarity
            The transform.
        """
        return Similarities.from_parameters(parameters[np.newaxis]).similarity(0)

    @staticmethod
    def _imputation_matrices(rows: Float64Array) -> Float64Array | None:
        """Return the imputation matrices of groups of rows, None when all are zero."""
        matrices = CorrespondenceRows.imputation_matrices(rows)
        return matrices if bool(np.any(matrices)) else None
