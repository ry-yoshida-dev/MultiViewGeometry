from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array

from ..direction_normalizer import DirectionNormalizer
from ..linear_algebra import LinearAlgebra


@dataclass(frozen=True, eq=False)
class RayHomography:
    """
    Homography ``f2 ~ H f1`` between the rays of two calibrated cameras.

    It maps the rays of the first camera toward the points of a plane, or toward
    any points when the cameras share their center, onto the rays of the second.
    For a plane ``n . X = d`` in the first camera's frame and the relative pose
    ``X -> R X + t``, ``H`` is a positive multiple of ``R + t n^T / d``. The sign is
    kept: ``H f1`` points along ``f2``, not away from it.

    Parameters
    ----------
    matrix : array_like
        H with shape (3, 3). It is scaled to unit Frobenius norm.

    Raises
    ------
    ValueError
        If the matrix does not have shape (3, 3), is not finite, or is singular.
    """

    matrix: Float64Array

    def __post_init__(self) -> None:
        """Validate the matrix and store a read-only copy of unit norm."""
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        if matrix.shape != (3, 3):
            raise ValueError(
                f"Invalid matrix: must have shape (3, 3), got shape {matrix.shape}."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Invalid matrix: must be finite.")
        if float(LinearAlgebra.determinants(matrix)) == 0.0:
            raise ValueError("Invalid matrix: must not be singular.")
        matrix /= np.linalg.norm(matrix)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def from_parameters(cls, parameters: Float64Array) -> RayHomography:
        """Create a homography from a parameter row ``H.ravel()`` with shape (9,)."""
        return cls(matrix=parameters.reshape(3, 3))

    @property
    def parameters(self) -> Float64Array:
        """Return the parameter row ``H.ravel()`` with shape (9,)."""
        return self.matrix.ravel().copy()

    @property
    def singular_values(self) -> Float64Array:
        """
        Return the singular values in decreasing order, scaled so the middle one is 1.

        At this scale a calibrated homography is exactly ``R + t n^T / d``.
        """
        values: Float64Array = np.linalg.svd(self.matrix, compute_uv=False)
        return values / values[1:2]

    @property
    def baseline_ratio(self) -> float:
        """
        Return the length of the translation over the distance of the plane, ``|t| / d``.

        For ``H = R (I + a n^T)`` with a unit normal, the singular values ``s1 >= 1 >=
        s3`` satisfy ``s1 s3 = 1 + a . n`` and ``s1^2 + s3^2 = 2 + 2 a . n + |a|^2``,
        hence ``|t| / d = |a| = s1 - s3`` exactly. Zero for a pure rotation.
        """
        values = self.singular_values
        return float(np.max(values) - np.min(values))

    def is_pure_rotation(self, tolerance: float = 1e-3) -> bool:
        """
        Tell whether the cameras share their center, within a tolerance.

        Parameters
        ----------
        tolerance : float, default 1e-3
            Largest :attr:`baseline_ratio` of a pure rotation. The default is the
            bound COLMAP puts on the entries of ``H^T H - I``, which are at most
            about ``2 |t| / d``. Noise of ``s`` radians on the rays of an estimated
            homography gives it a baseline ratio of the order of ``s``, so a
            tolerance a few times the noise suits real data.

        Raises
        ------
        ValueError
            If the tolerance is negative or not finite.
        """
        if not (np.isfinite(tolerance) and tolerance >= 0.0):
            raise ValueError(
                f"Invalid tolerance: must be non-negative and finite, got {tolerance}."
            )
        return self.baseline_ratio <= tolerance

    @property
    def inverse(self) -> RayHomography:
        """Return the homography from the second camera's rays to the first's."""
        return RayHomography(matrix=np.linalg.inv(self.matrix))

    def transfer(self, rays: npt.ArrayLike) -> Float64Array:
        """
        Map rays of the first camera, (N, 3), onto unit rays of the second.

        Raises
        ------
        ValueError
            If the rays do not have shape (N, 3) or are not finite.
        """
        array = DirectionNormalizer.vectors(rays, "rays")
        mapped = array @ self.matrix.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return mapped / LinearAlgebra.norms(mapped)[:, np.newaxis]
