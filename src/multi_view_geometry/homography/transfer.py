from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra
from ..ray_angles import RayAngles
from ..refinement import Linearization
from .distance import HomographyDistance


@dataclass(frozen=True, eq=False)
class HomographyTransfer:
    """
    First rays mapped by homographies and compared with the second rays.

    For a homography ``H`` and a ray pair ``(f1, f2)``, the first ray maps to
    ``u = H f1`` with direction ``v = u / |u|``. In an orthonormal basis ``(b1, b2)``
    of the plane normal to ``f2``, ``v`` has the cosine ``c = f2 . v`` and the sine
    vector ``p = (b1 . v, b2 . v)``; the geodesic error is ``e = theta p / |p|`` with
    ``theta = atan2(|p|, c)``. Moving ``f1`` within its tangent plane moves ``v`` by
    ``(I - v v^T) H / |u|``, and moving ``f2`` rotates the basis, so the first-order
    covariance of ``p`` under unit noise on both rays is proportional to
    ``C = W H H^T W^T / |u|^2 + c^2 I + p p^T``, where the rows of ``W`` are
    ``b_i - p_i (f2 + v) / (1 + c)``. The Sampson distance is ``sqrt(e^T C^-1 e)``.

    Attributes
    ----------
    rows : Float64Array
        Unit rows ``[f1, f2]`` with shape (N, 6).
    bases : Float64Array
        Orthonormal bases of the planes normal to the second rays, (N, 3, 2).
    """

    rows: Float64Array
    bases: Float64Array

    @classmethod
    def from_rows(cls, rows: Float64Array) -> HomographyTransfer:
        """Prepare the unit rows ``[f1, f2]`` (N, 6) for comparisons."""
        return cls(rows=rows, bases=LinearAlgebra.tangent_bases(rows[:, 3:]))

    def distances(
        self, matrices: Float64Array, distance: HomographyDistance
    ) -> Float64Array:
        """
        Return the distances in radians, (K, N), of homographies (K, 3, 3).

        Every quantity is a bilinear form ``x^T M y`` of per-row vectors and
        per-homography matrices, so all of them come from a few matrix products of
        the flattened homographies with the outer products ``y x^T`` of the rows,
        followed by elementwise arithmetic. A ray mapped to zero gets ``inf``, and
        so does one mapped exactly behind its second ray under the Sampson
        distance; the transfer angle reaches pi there.
        """
        match distance:
            case HomographyDistance.TRANSFER:
                cosines, first_sines, second_sines = self._mapped_forms(matrices)
                angles = np.arctan2(np.hypot(first_sines, second_sines), cosines)
                squared = cosines * cosines + first_sines * first_sines
                squared += second_sines * second_sines
                return np.where(np.greater(squared, 0.0), angles, np.inf)
            case HomographyDistance.SAMPSON:
                first, second, a, b, d = self._sampson_scalars(matrices)
                with np.errstate(divide="ignore", invalid="ignore"):
                    squared = (d * first * first - 2.0 * b * first * second) + (
                        a * second * second
                    )
                    squared /= a * d - b * b
                # The quadratic form is non-negative; rounding may leave it just below zero.
                return np.where(
                    np.isfinite(squared), np.sqrt(np.maximum(squared, 0.0)), np.inf
                )

    def residuals(
        self, matrices: Float64Array, distance: HomographyDistance
    ) -> Float64Array:
        """
        Return smooth residual vectors of homographies (K, 3, 3), for least squares.

        For the transfer distance the chords ``v - f2`` (K, N, 3), of norm
        ``2 sin(theta / 2)``; for the Sampson distance the whitened errors
        ``C^(-1/2) e`` (K, N, 2), whose norm is the distance.
        """
        match distance:
            case HomographyDistance.TRANSFER:
                mapped = self.rows[:, :3] @ np.swapaxes(matrices, -1, -2)
                return RayAngles.differences(self.rows[:, 3:], mapped)
            case HomographyDistance.SAMPSON:
                first, second, a, b, d = self._sampson_scalars(matrices)
                roots, scales = self._inverse_roots(a, b, d)
                return self._whitened(first, second, a, b, d, roots, scales)

    def linearization(
        self,
        matrix: Float64Array,
        tangents: Float64Array,
        distance: HomographyDistance,
    ) -> Linearization:
        """
        Return the residuals of one homography (3, 3) and their exact Jacobians.

        The Jacobians are taken along the tangent directions ``T_k`` (D, 3, 3),
        ``H -> H + sum_k s_k T_k``, by propagating the derivative of every
        intermediate quantity alongside it.

        Returns
        -------
        Linearization
            The residuals of :meth:`residuals`, (N, C), and their Jacobians,
            (N, C, D).
        """
        first = self.rows[:, :3]
        mapped = first @ matrix.T
        # The derivatives of H f1 along each tangent, (N, 3, D).
        mapped_derivatives = LinearAlgebra.einsum("kij,nj->nik", tangents, first)
        lengths = LinearAlgebra.norms(mapped)
        units = mapped / lengths[:, np.newaxis]
        length_derivatives = LinearAlgebra.einsum(
            "ni,nik->nk", units, mapped_derivatives
        )
        unit_derivatives = (
            mapped_derivatives
            - units[:, :, np.newaxis] * length_derivatives[:, np.newaxis]
        ) / lengths[:, np.newaxis, np.newaxis]
        match distance:
            case HomographyDistance.TRANSFER:
                return Linearization(
                    residuals=units - self.rows[:, 3:], jacobians=unit_derivatives
                )
            case HomographyDistance.SAMPSON:
                return self._sampson_linearization(
                    matrix,
                    tangents,
                    lengths,
                    units,
                    length_derivatives,
                    unit_derivatives,
                )

    def _outer_rows(
        self, pairs: tuple[tuple[Float64Array, Float64Array], ...]
    ) -> Float64Array:
        # The flattened outer products y x^T (9, P N) of the row vectors, so that
        # M.ravel() @ (y x^T).ravel() = y^T M x.
        outers = [
            (left[:, :, np.newaxis] * right[:, np.newaxis, :]).reshape(-1, 9)
            for left, right in pairs
        ]
        return np.concatenate(outers).T

    def _mapped_pairs(self) -> tuple[tuple[Float64Array, Float64Array], ...]:
        # (f2, f1), (b1, f1), (b2, f1): the components of H f1 along f2, b1, b2.
        first = self.rows[:, :3]
        return (
            (self.rows[:, 3:], first),
            (self.bases[..., 0], first),
            (self.bases[..., 1], first),
        )

    def _mapped_forms(
        self, matrices: Float64Array
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        # The components f2 . u, b1 . u and b2 . u of u = H f1, each (K, N).
        count = len(matrices)
        forms = matrices.reshape(count, 9) @ self._outer_rows(self._mapped_pairs())
        forms = forms.reshape(count, 3, -1)
        return (forms[:, 0], forms[:, 1], forms[:, 2])

    def _sampson_scalars(
        self, matrices: Float64Array
    ) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
        # The geodesic errors (e1, e2) and the covariance entries (C11, C12, C22),
        # each (K, N). With G = H H^T, u = H f1, v = u / |u| and h = (f2 + v) /
        # (1 + c), the entries of Q = W G W^T / |u|^2 expand into the bilinear
        # forms b_i^T G b_j, f2^T G b_j, f2^T G f2, b_i^T G H f1, f2^T G H f1 and
        # f1^T H^T G H f1.
        count = len(matrices)
        first = self.rows[:, :3]
        second = self.rows[:, 3:]
        base_first, base_second = self.bases[..., 0], self.bases[..., 1]
        gram = matrices @ np.swapaxes(matrices, -1, -2)
        gram_mapped = gram @ matrices
        stacked = np.concatenate(
            [matrices.reshape(count, 9), gram_mapped.reshape(count, 9)]
        )
        mapped = (stacked @ self._outer_rows(self._mapped_pairs())).reshape(
            2, count, 3, -1
        )
        cosines, first_sines, second_sines = (
            mapped[0, :, 0],
            mapped[0, :, 1],
            mapped[0, :, 2],
        )
        gram_second, gram_first_base, gram_second_base = (
            mapped[1, :, 0],
            mapped[1, :, 1],
            mapped[1, :, 2],
        )
        gram_forms = (
            gram.reshape(count, 9)
            @ self._outer_rows(
                (
                    (base_first, base_first),
                    (base_first, base_second),
                    (base_second, base_second),
                    (second, base_first),
                    (second, base_second),
                    (second, second),
                )
            )
        ).reshape(count, 6, -1)
        mapped_gram = (np.swapaxes(matrices, -1, -2) @ gram_mapped).reshape(
            count, 9
        ) @ self._outer_rows(((first, first),))
        squared_lengths = cosines * cosines + first_sines * first_sines
        squared_lengths += second_sines * second_sines
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            inverse = 1.0 / np.sqrt(squared_lengths)
            cosines = cosines * inverse
            first_sines = first_sines * inverse
            second_sines = second_sines * inverse
            sine_norms = np.hypot(first_sines, second_sines)
            angles = np.arctan2(sine_norms, cosines)
            gains = np.where(np.greater(sine_norms, 0.0), angles / sine_norms, 1.0)
            halves = 1.0 / (1.0 + cosines)
            # h^T G b_j, h^T G h, and W G W^T / |u|^2.
            first_base = halves * (gram_forms[:, 3] + gram_first_base * inverse)
            second_base = halves * (gram_forms[:, 4] + gram_second_base * inverse)
            middle = (
                halves
                * halves
                * (
                    gram_forms[:, 5]
                    + inverse * (2.0 * gram_second + inverse * mapped_gram)
                )
            )
            squared_inverse = inverse * inverse
            squared_cosines = cosines * cosines
            a = (
                gram_forms[:, 0]
                - first_sines * (2.0 * first_base - first_sines * middle)
            ) * squared_inverse + (squared_cosines + first_sines * first_sines)
            b = (
                gram_forms[:, 1]
                - second_sines * first_base
                - first_sines * (second_base - second_sines * middle)
            ) * squared_inverse + first_sines * second_sines
            d = (
                gram_forms[:, 2]
                - second_sines * (2.0 * second_base - second_sines * middle)
            ) * squared_inverse + (squared_cosines + second_sines * second_sines)
        is_defined = np.greater(squared_lengths, 0.0) & np.greater(1.0 + cosines, 0.0)
        first_errors = np.where(is_defined, gains * first_sines, np.inf)
        second_errors = np.where(is_defined, gains * second_sines, np.inf)
        return (first_errors, second_errors, a, b, d)

    @staticmethod
    def _inverse_roots(
        a: Float64Array, b: Float64Array, d: Float64Array
    ) -> tuple[Float64Array, Float64Array]:
        # For symmetric positive definite 2 x 2 matrices C = [[a, b], [b, d]], the
        # square root of the determinant s and t = sqrt(tr C + 2 s), so that
        # C^(-1/2) = ((tr C + s) I - C) / (s t).
        roots = np.sqrt(np.maximum(a * d - b * b, 0.0))
        scales = np.sqrt(a + d + 2.0 * roots)
        return (roots, scales)

    @staticmethod
    def _whitened(
        first: Float64Array,
        second: Float64Array,
        a: Float64Array,
        b: Float64Array,
        d: Float64Array,
        roots: Float64Array,
        scales: Float64Array,
    ) -> Float64Array:
        # C^(-1/2) e by the closed form of the inverse square root, (..., 2).
        with np.errstate(divide="ignore", invalid="ignore"):
            factors = 1.0 / (roots * scales)
            whitened = np.stack(
                [
                    ((d + roots) * first - b * second) * factors,
                    ((a + roots) * second - b * first) * factors,
                ],
                axis=-1,
            )
        return np.where(np.isfinite(whitened), whitened, np.inf)

    def _sampson_linearization(
        self,
        matrix: Float64Array,
        tangents: Float64Array,
        lengths: Float64Array,
        units: Float64Array,
        length_derivatives: Float64Array,
        unit_derivatives: Float64Array,
    ) -> Linearization:
        # Forward-mode differentiation of C^(-1/2) e: every quantity x of shape
        # (N, ...) carries its derivatives dx of shape (N, ..., D).
        second = self.rows[:, 3:]
        bases = self.bases
        cosines = LinearAlgebra.dot(units, second)
        cosine_derivatives = LinearAlgebra.einsum(
            "ni,nik->nk", second, unit_derivatives
        )
        sines = LinearAlgebra.einsum("ni,nij->nj", units, bases)
        sine_derivatives = LinearAlgebra.einsum("nij,nik->njk", bases, unit_derivatives)
        sine_norms = np.hypot(sines[..., 0], sines[..., 1])
        is_moved = np.greater(sine_norms, 0.0)
        safe_norms = np.where(is_moved, sine_norms, 1.0)
        directions = np.where(
            is_moved[:, np.newaxis], sines / safe_norms[:, np.newaxis], 0.0
        )
        angles = np.arctan2(sine_norms, cosines)
        gains = np.where(is_moved, angles / safe_norms, 1.0)
        errors = gains[:, np.newaxis] * sines
        # With theta = atan2(|p|, c) and g = theta / |p|, de = g dp - p dc
        # + (c - g) (p^ . dp) p^, which stays bounded as |p| vanishes.
        along = LinearAlgebra.einsum("nj,njk->nk", directions, sine_derivatives)
        error_derivatives = (
            gains[:, np.newaxis, np.newaxis] * sine_derivatives
            - sines[:, :, np.newaxis] * cosine_derivatives[:, np.newaxis]
            + ((cosines - gains)[:, np.newaxis] * along)[:, np.newaxis]
            * directions[:, :, np.newaxis]
        )
        # h = (f2 + v) / (1 + c) and the rows of W, b_i - p_i h.
        denominators = 1.0 + cosines
        halves = (second + units) / denominators[:, np.newaxis]
        half_derivatives = (
            unit_derivatives
            - halves[:, :, np.newaxis] * cosine_derivatives[:, np.newaxis]
        ) / denominators[:, np.newaxis, np.newaxis]
        rows = (
            np.swapaxes(bases, -1, -2) - sines[:, :, np.newaxis] * halves[:, np.newaxis]
        )
        row_derivatives = -(
            sine_derivatives[:, :, np.newaxis] * halves[:, np.newaxis, :, np.newaxis]
            + sines[:, :, np.newaxis, np.newaxis] * half_derivatives[:, np.newaxis]
        )
        # Q = W G W^T / |u|^2 with G = H H^T, dG = T H^T + H T^T.
        gram = matrix @ matrix.T
        gram_derivatives = LinearAlgebra.einsum("kij,lj->ilk", tangents, matrix)
        gram_derivatives = gram_derivatives + np.swapaxes(gram_derivatives, 0, 1)
        products = rows @ gram
        squared_lengths = lengths * lengths
        quadratic = (products @ np.swapaxes(rows, -1, -2)) / squared_lengths[
            :, np.newaxis, np.newaxis
        ]
        cross_terms = LinearAlgebra.einsum("nia,njak->nijk", products, row_derivatives)
        quadratic_derivatives = (
            cross_terms
            + np.swapaxes(cross_terms, 1, 2)
            + LinearAlgebra.einsum("nia,abk,njb->nijk", rows, gram_derivatives, rows)
        ) / squared_lengths[:, np.newaxis, np.newaxis, np.newaxis]
        quadratic_derivatives -= (
            2.0
            * quadratic[..., np.newaxis]
            * (length_derivatives / lengths[:, np.newaxis])[:, np.newaxis, np.newaxis]
        )
        # C = Q + c^2 I + p p^T.
        identity = np.eye(2)
        covariances = (
            quadratic
            + (cosines * cosines)[:, np.newaxis, np.newaxis] * identity
            + sines[:, :, np.newaxis] * sines[:, np.newaxis, :]
        )
        outer_derivatives = (
            sine_derivatives[:, :, np.newaxis] * sines[:, np.newaxis, :, np.newaxis]
        )
        covariance_derivatives = (
            quadratic_derivatives
            + (2.0 * cosines[:, np.newaxis] * cosine_derivatives)[
                :, np.newaxis, np.newaxis
            ]
            * identity[np.newaxis, :, :, np.newaxis]
            + outer_derivatives
            + np.swapaxes(outer_derivatives, 1, 2)
        )
        # r = n / (s t) with n = (tr C + s) e - C e, s = sqrt(det C) and
        # t = sqrt(tr C + 2 s).
        a, b, d = covariances[:, 0, 0], covariances[:, 0, 1], covariances[:, 1, 1]
        roots, scales = self._inverse_roots(a, b, d)
        residuals = self._whitened(errors[:, 0], errors[:, 1], a, b, d, roots, scales)
        da = covariance_derivatives[:, 0, 0]
        db = covariance_derivatives[:, 0, 1]
        dd = covariance_derivatives[:, 1, 1]
        determinant_derivatives = (
            d[:, np.newaxis] * da + a[:, np.newaxis] * dd - 2.0 * b[:, np.newaxis] * db
        )
        root_derivatives = determinant_derivatives / (2.0 * roots[:, np.newaxis])
        trace_derivatives = da + dd
        scale_derivatives = (trace_derivatives + 2.0 * root_derivatives) / (
            2.0 * scales[:, np.newaxis]
        )
        traces = a + d
        numerator_derivatives = (
            (trace_derivatives + root_derivatives)[:, np.newaxis]
            * errors[:, :, np.newaxis]
            + (traces + roots)[:, np.newaxis, np.newaxis] * error_derivatives
            - LinearAlgebra.einsum("nijk,nj->nik", covariance_derivatives, errors)
            - LinearAlgebra.einsum("nij,njk->nik", covariances, error_derivatives)
        )
        jacobians = numerator_derivatives / (roots * scales)[:, np.newaxis, np.newaxis]
        jacobians -= (
            residuals[:, :, np.newaxis]
            * (
                root_derivatives / roots[:, np.newaxis]
                + scale_derivatives / scales[:, np.newaxis]
            )[:, np.newaxis]
        )
        return Linearization(residuals=residuals, jacobians=jacobians)
