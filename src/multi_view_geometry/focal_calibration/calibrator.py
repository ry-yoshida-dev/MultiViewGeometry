from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import scipy.sparse as sparse
from array_type import BoolArray, Float64Array, IntegerArray
from scipy.optimize import least_squares

from .fetzer_residual_calculator import FetzerResidualCalculator
from .result import FocalCalibrationResult

# Eigenvalue of the information over the largest that counts as zero, and squared
# share of a camera in the null vectors above which it is undetermined.
_RANK_TOLERANCE = 1e-12


@dataclass(frozen=True)
class FocalCalibrator:
    """
    Focal lengths of many cameras from the fundamental matrices of their pairs.

    GLOMAP's view graph calibration (glomap/estimators/view_graph_calibration.cc):
    one focal length per camera, shared by both axes, minimizes the Cauchy-robust
    sum of the :class:`FetzerResidualCalculator` of every pair, bounded below, with the
    focal lengths of cameras with a trusted prior held. A refined focal length
    that moved by more than the ratio from its start is discarded for the start,
    and pairs whose residual norm at the result exceeds the maximum are flagged
    as inconsistent. The defaults are GLOMAP's but for one check GLOMAP does not
    make, a refined focal length is also discarded when the pairs leave it
    uncertain, and for a tighter stop: with GLOMAP's function tolerance of 1e-5
    and limit of 100, a ring of 10 cameras with one start off by a factor of
    0.14 to 5 stopped on the flat tail of the Cauchy loss short of the true
    focal length for most such starts, and which ones depended on the BLAS
    rounding; with 1e-8 every start reached it within 220 residual
    evaluations. When the optical axes of the cameras meet in one point, as when
    every camera of a ring fixates the same center, the fundamental matrices do
    not determine the focal lengths (Bougnoux, 1998); on such a ring of 60
    cameras with a true focal length of 700 pixels the robust problem reached
    647 pixels from a start at 700 and 109 from 840, with relative
    uncertainties of 3 and 6 percent, where a ring whose cameras look at
    scattered points reached 697 from 560, 700, and 840 alike, with 0.2
    percent.

    Parameters
    ----------
    loss_scale : float, default 1e-2
        Scale of the Cauchy loss of the residuals. GLOMAP's.
    max_iterations : int, default 1000
        Largest number of residual evaluations of the trust-region solver,
        each at most one iteration. GLOMAP's ``max_num_iterations`` is 100.
    function_tolerance : float, default 1e-8
        Relative decrease of the cost below which the solver stops. GLOMAP's
        is 1e-5, which stops early on starts far from the focal length.
    smallest_focal : float, default 1e-3
        Lower bound of the focal lengths in pixels. GLOMAP's.
    max_change_ratio : float, default 10.0
        Largest ratio, either way, between a refined and a starting focal
        length for the refinement to be kept. GLOMAP's 0.1 to 10.
    max_residual : float, default 2.0
        Largest norm of a pair's residuals for it to be consistent. GLOMAP's
        ``thres_two_view_error``.
    max_uncertainty : float, default 0.01
        Largest relative standard deviation of a refined focal length for the
        refinement to be kept; infinity keeps every refinement, as GLOMAP does.

    Raises
    ------
    ValueError
        If a scale, tolerance, or bound is not positive and finite, the
        uncertainty not positive, the ratio not above 1, or the iteration limit
        not positive.
    """

    loss_scale: float = 1e-2
    max_iterations: int = 1000
    function_tolerance: float = 1e-8
    smallest_focal: float = 1e-3
    max_change_ratio: float = 10.0
    max_residual: float = 2.0
    max_uncertainty: float = 0.01

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("loss_scale", self.loss_scale),
            ("function_tolerance", self.function_tolerance),
            ("smallest_focal", self.smallest_focal),
            ("max_residual", self.max_residual),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if not (self.max_uncertainty > 0.0):
            raise ValueError(
                f"Invalid max_uncertainty: must be positive, got {self.max_uncertainty}."
            )
        if not (math.isfinite(self.max_change_ratio) and self.max_change_ratio > 1.0):
            raise ValueError(
                f"Invalid max_change_ratio: must be finite and above 1, got {self.max_change_ratio}."
            )
        if self.max_iterations < 1:
            raise ValueError(
                f"Invalid max_iterations: must be positive, got {self.max_iterations}."
            )

    def calibrate(
        self,
        fundamentals: Float64Array,
        pairs: IntegerArray,
        principal_points: Float64Array,
        focals: Float64Array,
        is_fixed: BoolArray,
    ) -> FocalCalibrationResult:
        """
        Refine the focal lengths of the cameras.

        Parameters
        ----------
        fundamentals : Float64Array
            Fundamental matrix in pixels of each pair, with
            ``x_j^T F x_i = 0`` for the pair (i, j), (P, 3, 3).
        pairs : IntegerArray
            Cameras (i, j) of each pair, (P, 2).
        principal_points : Float64Array
            Principal point of each camera in pixels, (C, 2).
        focals : Float64Array
            Starting focal length of each camera in pixels, (C,).
        is_fixed : BoolArray
            Whether each camera's focal length is held, (C,).

        Raises
        ------
        ValueError
            If the shapes disagree, a camera index is out of range, or a
            starting focal length is not positive and finite.
        """
        camera_count = len(focals)
        pair_count = len(pairs)
        if (
            fundamentals.shape != (pair_count, 3, 3)
            or pairs.shape != (pair_count, 2)
            or principal_points.shape != (camera_count, 2)
            or is_fixed.shape != (camera_count,)
        ):
            raise ValueError("Invalid inputs: the shapes disagree.")
        if pair_count and (np.any(pairs < 0) or np.any(pairs >= camera_count)):
            raise ValueError("Invalid pairs: camera indices out of range.")
        if not np.all(np.isfinite(focals) & (focals > 0.0)):
            raise ValueError("Invalid focals: must be positive and finite.")
        coefficients = FetzerResidualCalculator.coefficients(
            fundamentals, principal_points[pairs[:, 0]], principal_points[pairs[:, 1]]
        )
        is_paired = np.zeros(camera_count, dtype=np.bool_)
        is_paired[pairs.ravel()] = True
        free = np.flatnonzero(is_paired & ~is_fixed)
        refined = focals.astype(np.float64, copy=True)
        is_refined = np.zeros(camera_count, dtype=np.bool_)
        uncertainties = np.full(camera_count, np.nan)
        is_converged = True
        if len(free):
            columns = np.full(camera_count, -1, dtype=np.int64)
            columns[free] = np.arange(len(free))

            def residuals(values: Float64Array) -> Float64Array:
                current = focals.astype(np.float64, copy=True)
                current[free] = values
                return FetzerResidualCalculator.residuals(
                    coefficients, current[pairs[:, 0]], current[pairs[:, 1]]
                ).ravel()

            rows = np.repeat(np.arange(2 * pair_count), 2)
            ends = np.repeat(pairs, 2, axis=0).ravel()
            is_free_end = columns[ends] >= 0
            sparsity = sparse.csr_array(
                (
                    np.ones(int(is_free_end.sum())),
                    (rows[is_free_end], columns[ends[is_free_end]]),
                ),
                shape=(2 * pair_count, len(free)),
            )
            start = np.maximum(focals[free], 2.0 * self.smallest_focal)
            # SciPy's bounded trust region needs a dense Jacobian for a
            # single unknown, whose subspace step is one-dimensional.
            solution = least_squares(
                residuals,
                start,
                jac_sparsity=sparsity if len(free) > 1 else None,
                bounds=(self.smallest_focal, np.inf),
                loss="cauchy",
                f_scale=self.loss_scale,
                ftol=self.function_tolerance,
                max_nfev=self.max_iterations,
                method="trf",
            )
            values = np.asarray(solution.x, dtype=np.float64)
            is_converged = int(solution.status) > 0
            current = focals.astype(np.float64, copy=True)
            current[free] = values
            uncertainties[free] = self._uncertainties(
                coefficients, pairs, current, free
            )
            ratios = values / focals[free]
            is_kept = (
                (ratios <= self.max_change_ratio)
                & (ratios >= 1.0 / self.max_change_ratio)
                & np.less_equal(uncertainties[free], self.max_uncertainty)
            )
            refined[free[is_kept]] = values[is_kept]
            is_refined[free[is_kept]] = True
        pair_residuals = FetzerResidualCalculator.residuals(
            coefficients, refined[pairs[:, 0]], refined[pairs[:, 1]]
        )
        return FocalCalibrationResult(
            focals=refined,
            is_refined=is_refined,
            uncertainties=uncertainties,
            pair_residuals=pair_residuals,
            is_pair_consistent=np.linalg.norm(pair_residuals, axis=1)
            <= self.max_residual,
            is_converged=is_converged,
        )

    def _uncertainties(
        self,
        coefficients: Float64Array,
        pairs: IntegerArray,
        focals: Float64Array,
        free: IntegerArray,
    ) -> Float64Array:
        # Relative standard deviations of the free focal lengths from the
        # covariance s² H⁻¹ of the robust problem at the solution, as SciPy
        # and Ceres scale it: H = Jᵀ W J with the curvature of the Cauchy loss,
        # W = max(ρ' + 2 z ρ'', 0) at z = (r / scale)², so that residuals in
        # its tail add no information, and s² the robust cost per degree of
        # freedom. H is taken in relative focal lengths, and a camera that a null
        # vector of H moves is undetermined, with an infinite deviation, while the
        # others keep theirs. Each residual depends on the two focal lengths of its
        # pair only, so central differences of all pairs at once give J.
        first, second = focals[pairs[:, 0]], focals[pairs[:, 1]]
        residuals = FetzerResidualCalculator.residuals(coefficients, first, second)
        derivatives: list[Float64Array] = []
        for is_first in (True, False):
            steps = 1e-6 * (first if is_first else second)
            shift = steps[:, np.newaxis]
            if is_first:
                forward = FetzerResidualCalculator.residuals(
                    coefficients, first + steps, second
                )
                backward = FetzerResidualCalculator.residuals(
                    coefficients, first - steps, second
                )
            else:
                forward = FetzerResidualCalculator.residuals(
                    coefficients, first, second + steps
                )
                backward = FetzerResidualCalculator.residuals(
                    coefficients, first, second - steps
                )
            derivatives.append((forward - backward) / (2.0 * shift))
        scaled = (residuals / self.loss_scale) ** 2
        weights = np.maximum((1.0 - scaled) / (1.0 + scaled) ** 2, 0.0)
        columns = np.full(len(focals), -1, dtype=np.int64)
        columns[free] = np.arange(len(free))
        ends = columns[pairs]
        information = np.zeros((len(free), len(free)))
        for row in range(2):
            for column in range(2):
                is_used = (ends[:, row] >= 0) & (ends[:, column] >= 0)
                products: Float64Array = np.sum(
                    weights * derivatives[row] * derivatives[column], axis=1
                )
                np.add.at(
                    information,
                    (ends[is_used, row], ends[is_used, column]),
                    products[is_used],
                )
        degrees = residuals.size - len(free)
        if degrees <= 0:
            return np.full(len(free), np.inf)
        information *= focals[free][:, np.newaxis] * focals[free]
        eigenvalues, eigenvectors = np.linalg.eigh(information)
        is_null = np.less_equal(
            eigenvalues, _RANK_TOLERANCE * max(float(np.max(eigenvalues)), 0.0)
        )
        squared_vectors: Float64Array = eigenvectors**2
        is_undetermined = np.greater(
            np.sum(squared_vectors[:, is_null], axis=1), _RANK_TOLERANCE
        )
        robust_cost = math.fsum(cast(list[float], np.log1p(scaled).ravel().tolist()))
        variance = self.loss_scale**2 * robust_cost / degrees
        inverse_eigenvalues = np.where(
            is_null, 0.0, 1.0 / np.where(is_null, 1.0, eigenvalues)
        )
        deviations = np.sqrt(variance * (squared_vectors @ inverse_eigenvalues))
        return np.where(is_undetermined, np.inf, deviations)
