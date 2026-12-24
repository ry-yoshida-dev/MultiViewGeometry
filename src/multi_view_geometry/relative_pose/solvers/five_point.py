from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ...linear_algebra import LinearAlgebra
from ..essential_matrices import EssentialMatrices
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
_SHIFT = 1e-13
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
    the eigenvector of each candidate real eigenvalue follows from one step of
    inverse iteration, and is polished by Gauss-Newton on the homogeneous
    constraints before the constraints themselves decide whether it is a real
    solution, so nearly double roots are neither lost nor kept inaccurate. Each
    matrix is split without a decomposition, and one correspondence chooses the
    pose before all five are checked. It works for planar scenes, where the
    eight-point method degenerates.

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
        constraints = EssentialMatrices.constraint_rows(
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
        magnitudes = np.maximum(1.0, np.abs(eigenvalues.real))
        is_usable = is_solvable[:, np.newaxis] & np.isfinite(eigenvalues.real)
        real_samples, real_roots = np.nonzero(
            np.equal(eigenvalues.imag, 0.0) & is_usable
        )
        # A nearly real complex pair may be two close real roots that the eigenvalue
        # computation merged; one start on either side of its real part lets the
        # polishing find both.
        pair_samples, pair_roots = np.nonzero(
            np.greater(eigenvalues.imag, 0.0)
            & np.less_equal(eigenvalues.imag, _IMAGINARY_TOLERANCE * magnitudes)
            & is_usable
        )
        pair_values = eigenvalues[pair_samples, pair_roots]
        sample_indices = np.concatenate([real_samples, pair_samples, pair_samples])
        shifts = np.concatenate(
            [
                eigenvalues.real[real_samples, real_roots]
                + _SHIFT * magnitudes[real_samples, real_roots],
                pair_values.real + pair_values.imag,
                pair_values.real - pair_values.imag,
            ]
        )
        shifted = actions[sample_indices] - shifts[:, np.newaxis, np.newaxis] * np.eye(
            10
        )
        vectors, is_regular = LinearAlgebra.regular_solve(
            shifted, np.broadcast_to(_PROBE[:, np.newaxis], (len(shifts), 10, 1))
        )
        points = vectors[:, 6:, 0]
        lengths = np.linalg.norm(points, axis=-1, keepdims=True)
        is_regular &= np.isfinite(lengths[:, 0]) & np.greater(lengths[:, 0], 0.0)
        points = np.where(is_regular[:, np.newaxis], points, 1.0) / np.where(
            is_regular[:, np.newaxis], lengths, 2.0
        )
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
