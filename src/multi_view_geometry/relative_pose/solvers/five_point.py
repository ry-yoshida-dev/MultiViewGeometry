from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...linear_algebra import LinearAlgebra
from ..essential_matrix_algebra import EssentialMatrixAlgebra
from ..five_point_polynomials import FivePointPolynomials
from ..solver import RelativePoseSolver

_BASIS_MIXING, _ = np.linalg.qr(
    np.array(
        [
            [0.62, -0.31, 0.47, 0.18],
            [0.25, 0.71, -0.12, 0.53],
            [-0.44, 0.17, 0.66, 0.29],
            [0.36, 0.41, 0.22, -0.69],
        ]
    )
)
# Right-hand side of the inverse iteration that recovers eigenvectors.
_PROBE = np.array([0.31, -0.72, 0.18, 0.55, -0.27, 0.64, -0.43, 0.12, 0.83, -0.36])
# Complex eigenvalues within this relative distance of the real axis are polished
# too; the constraints decide afterwards which of them are solutions.
_IMAGINARY_TOLERANCE = 1e-2
# Eigenvalues this close to the real axis start once, at their real part.
_REAL_TOLERANCE = 1e-10
# Relative offsets of the inverse-iteration shifts, tried in turn while the shifted
# matrix is singular.
_SHIFTS = (1e-13, 1e-9, 1e-6)
_RESIDUAL_TOLERANCE = 1e-9
_PENDING_TOLERANCE = 1e-4
_PENDING_ITERATIONS = 6


@dataclass(frozen=True)
class FivePointRelativePoseSolver(RelativePoseSolver):
    """
    Minimal relative pose from five ray pairs (Stewenius, Engels and Nistér, 2006).

    The essential matrix lies in the four-dimensional null space of the five
    epipolar constraints, taken from a QR decomposition. Its ten cubic constraints
    are reduced to a 10 x 10 action matrix whose real eigenvalues give up to ten
    essential matrices per sample. Only the eigenvalues are computed for all ten;
    every eigenvalue near the real axis, however the eigenvalue solver rounded it,
    starts one step of inverse iteration, retried farther from the eigenvalue if
    the shifted matrix is singular in floating point. Each start is polished by
    Gauss-Newton on the homogeneous constraints before the constraints themselves
    decide whether it is a real solution, so no platform-dependent rounding of the
    eigenvalues decides, and nearly double roots are neither lost nor kept
    inaccurate. Each matrix is split without a decomposition, and all five
    correspondences vote for the pose they put in front. It works for planar
    scenes, where the eight-point method degenerates.

    Parameters
    ----------
    polishing_iterations : int, default 2
        Gauss-Newton steps on each solution of the constraints.

    Raises
    ------
    ValueError
        If the number of polishing iterations is negative.
    """

    polishing_iterations: int = 2

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.polishing_iterations < 0:
            raise ValueError(
                "Invalid polishing iterations: must not be negative, got "
                + f"{self.polishing_iterations}."
            )

    @property
    @override
    def sample_size(self) -> int:
        """Return 5."""
        return 5

    @override
    def solve_minimal(self, samples: Float64Array) -> Float64Array:
        """
        Solve each sample of five rows (B, 5, 6) for its poses (K, 12).
        """
        constraints = EssentialMatrixAlgebra.constraint_rows(
            samples[..., :3], samples[..., 3:]
        )
        orthogonal, _ = np.linalg.qr(np.swapaxes(constraints, -1, -2), mode="complete")
        # The null-space basis may be aligned with the scene, such as one orthogonal
        # to the pure-translation solution, which would put that solution at w = 0;
        # a fixed generic rotation of the basis keeps the eigenvalues finite.
        bases = np.swapaxes(orthogonal[..., 5:] @ _BASIS_MIXING.T, -1, -2)
        coefficients = FivePointPolynomials.coefficients(bases.reshape(-1, 4, 3, 3))
        actions, is_solvable = FivePointPolynomials.action_matrices(coefficients)
        eigenvalues = np.linalg.eigvals(actions)
        sample_indices, shifts = self._starts(
            eigenvalues.real, eigenvalues.imag, is_solvable
        )
        points, is_regular = self._eigenvectors(actions[sample_indices], shifts)
        tables = FivePointPolynomials.derivative_tables(coefficients)[sample_indices]
        points, residuals = FivePointPolynomials.polished(
            tables, points, self.polishing_iterations
        )
        scales = np.max(np.abs(coefficients), axis=(-1, -2))[sample_indices]
        # Newton's method slows down near a double root; candidates on their way
        # to one get more steps.
        is_pending = is_regular & np.greater(residuals, _RESIDUAL_TOLERANCE * scales)
        is_pending &= np.less_equal(residuals, _PENDING_TOLERANCE * scales)
        if bool(np.any(is_pending)):
            points[is_pending], residuals[is_pending] = FivePointPolynomials.polished(
                tables[is_pending], points[is_pending], _PENDING_ITERATIONS
            )
        is_kept = is_regular & np.less_equal(residuals, _RESIDUAL_TOLERANCE * scales)
        matrices = np.squeeze(
            points[is_kept, np.newaxis, :]
            @ bases.reshape(-1, 4, 9)[sample_indices[is_kept]],
            1,
        )
        return self.poses_in_front(
            matrices.reshape(-1, 3, 3), samples, sample_indices[is_kept]
        )

    @staticmethod
    def _starts(
        real_parts: Float64Array, imaginary_parts: Float64Array, is_solvable: BoolArray
    ) -> tuple[IntegerArray, Float64Array]:
        # The sample and the real shift of each start of the polishing. Every
        # eigenvalue within a relative distance of the real axis starts one, whether
        # the eigenvalue solver returned it as real or not, so no exact test on its
        # output decides; a nearly real complex pair may be two close real roots
        # that the eigenvalue computation merged, and one start on either side of
        # its real part lets the polishing find both.
        signs = imaginary_parts
        imaginary_parts = np.abs(imaginary_parts)
        magnitudes = np.maximum(1.0, np.abs(real_parts))
        is_near = np.less_equal(imaginary_parts, _IMAGINARY_TOLERANCE * magnitudes)
        is_near &= is_solvable[:, np.newaxis] & np.isfinite(real_parts)
        # One start per eigenvalue counted as real, two per pair: a pair is kept by
        # its member with the positive imaginary part.
        is_real = is_near & np.less_equal(imaginary_parts, _REAL_TOLERANCE * magnitudes)
        is_pair = is_near & ~is_real & np.greater(signs, 0.0)
        real_samples, real_roots = np.nonzero(is_real)
        pair_samples, pair_roots = np.nonzero(is_pair)
        pair_centers = real_parts[pair_samples, pair_roots]
        pair_offsets = imaginary_parts[pair_samples, pair_roots]
        sample_indices = np.concatenate([real_samples, pair_samples, pair_samples])
        shifts = np.concatenate(
            [
                real_parts[real_samples, real_roots],
                pair_centers + pair_offsets,
                pair_centers - pair_offsets,
            ]
        )
        return (sample_indices, shifts)

    @staticmethod
    def _eigenvectors(
        actions: Float64Array, shifts: Float64Array
    ) -> tuple[Float64Array, BoolArray]:
        # Unit points (K, 4) from one step of inverse iteration on each action
        # matrix (K, 10, 10) near its shift, and whether each was found. A shift
        # within rounding of an eigenvalue may make the shifted matrix exactly
        # singular in floating point, depending on the platform's LAPACK; such
        # candidates are retried with shifts farther away, which costs only
        # polishing steps.
        count = len(shifts)
        points = np.full((count, 4), 0.5)
        is_found = np.zeros(count, dtype=np.bool_)
        scales = np.maximum(1.0, np.abs(shifts))
        identity = np.eye(10)
        for offset in _SHIFTS:
            pending = np.flatnonzero(~is_found)
            if len(pending) == 0:
                break
            shifted = actions[pending] - (
                (shifts[pending] + offset * scales[pending])[:, np.newaxis, np.newaxis]
                * identity
            )
            vectors, is_regular = LinearAlgebra.regular_solve(
                shifted, np.broadcast_to(_PROBE[:, np.newaxis], (len(pending), 10, 1))
            )
            candidates = vectors[:, 6:, 0]
            lengths = np.linalg.norm(candidates, axis=-1)
            is_regular &= np.isfinite(lengths) & np.greater(lengths, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                units = candidates / lengths[:, np.newaxis]
            found = pending[is_regular]
            points[found] = units[is_regular]
            is_found[found] = True
        return (points, is_found)
