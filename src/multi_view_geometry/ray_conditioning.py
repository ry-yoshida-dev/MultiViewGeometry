from __future__ import annotations

import numpy as np
from array_type import Float64Array

# Eigenvalues of the second moments are kept at least this fraction of the largest,
# so that rays spanning only a plane still give an invertible transform.
_EIGENVALUE_FLOOR = 1e-12


class RayConditioning:
    """
    Whitening of batches of rays, the conditioning of linear solvers on the sphere.

    Hartley's normalization of image points, centred at the origin with an average
    distance of sqrt(2), makes the second moments of their homogeneous vectors close
    to the identity. Whitening generalizes it to rays of any field of view: the
    transform ``T = M^(-1/2)`` of the weighted second moments ``M = sum w f f^T /
    sum w`` makes the moments of ``T f`` exactly the identity. Rays of a narrow field
    of view are stretched across their spread, so the columns of a linear system
    built from them have comparable scales; rays that already cover the sphere are
    barely changed.
    """

    @staticmethod
    def whitening(
        rays: Float64Array, weights: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        """
        Return the whitening transforms of weighted rays and their inverses.

        Parameters
        ----------
        rays : Float64Array
            Unit rays with shape (B, N, 3).
        weights : Float64Array
            Non-negative weight of each ray, with shape (B, N), not all zero.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Symmetric transforms ``M^(-1/2)`` and their inverses ``M^(1/2)``, each
            with shape (B, 3, 3).
        """
        totals = np.sum(weights, axis=-1)
        moments = (np.swapaxes(rays, -1, -2) * weights[:, np.newaxis, :]) @ rays
        moments /= totals[:, np.newaxis, np.newaxis]
        eigenvalues, eigenvectors = np.linalg.eigh(moments)
        floors = _EIGENVALUE_FLOOR * eigenvalues[:, -1:]
        roots = np.sqrt(np.maximum(eigenvalues, floors))
        transposed = np.swapaxes(eigenvectors, -1, -2)
        transforms = (eigenvectors / roots[:, np.newaxis, :]) @ transposed
        inverses = (eigenvectors * roots[:, np.newaxis, :]) @ transposed
        return (transforms, inverses)
