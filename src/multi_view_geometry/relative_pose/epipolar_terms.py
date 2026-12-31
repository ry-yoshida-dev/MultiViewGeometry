from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..linear_algebra import LinearAlgebra
from ..pose_parameters import PoseParameters
from .epipolar_distance import EpipolarDistance
from .essential_matrix_algebra import EssentialMatrixAlgebra


@dataclass(frozen=True, eq=False)
class EpipolarTerms:
    """
    Algebraic epipolar errors of unit ray pairs and the traces that scale them.

    For a pose ``(R, t)`` with unit ``t`` and rays ``f1``, ``f2``, the error is
    ``e = f2 . (t x R f1)`` and the trace is ``tr = |t x R f1|^2 + |t x f2|^2``,
    the trace of the Gram matrix of the two rays projected onto the plane normal to
    ``t``. Its determinant is ``e^2``, so both epipolar distances follow from the
    pair ``(e, tr)``.

    Attributes
    ----------
    errors : Float64Array
        Algebraic errors with shape (K, N).
    traces : Float64Array
        Traces with shape (K, N).
    """

    errors: Float64Array
    traces: Float64Array

    @classmethod
    def from_poses(cls, parameters: Float64Array, rows: Float64Array) -> EpipolarTerms:
        """
        Compute the terms of poses (K, 12) and unit rows (N, 6) by matrix products.

        Every term is one product with an inner dimension of at most nine:
        ``e = E.ravel() @ (f2 f1^T).ravel()``, ``t . R f1 = (R^T t) . f1`` and
        ``t . f2``, so that ``tr = 2 - (t . R f1)^2 - (t . f2)^2``.
        """
        rotations = PoseParameters.rotations(parameters)
        translations = PoseParameters.translations(parameters)
        units = translations / LinearAlgebra.norms(translations)[:, np.newaxis]
        matrices = EssentialMatrixAlgebra.from_poses(rotations, units)
        first = rows[:, :3]
        second = rows[:, 3:]
        products = EssentialMatrixAlgebra.constraint_rows(first, second)
        errors = matrices.reshape(-1, 9) @ products.T
        first_cosines = np.squeeze(units[:, np.newaxis, :] @ rotations, 1) @ first.T
        second_cosines = units @ second.T
        traces = 2.0 - first_cosines * first_cosines - second_cosines * second_cosines
        return cls(errors=errors, traces=np.maximum(traces, 0.0))

    @classmethod
    def with_derivatives(
        cls, parameters: Float64Array, rows: Float64Array, tangents: Float64Array
    ) -> tuple[EpipolarTerms, Float64Array, Float64Array]:
        """
        Compute the terms of one pose (12,) and their derivatives in local coordinates.

        The local coordinates are a rotation vector ``w`` applied on the left,
        ``R -> exp(w) R``, and a tilt ``d`` of the translation along ``tangents``,
        ``t -> unit(t + tangents @ d)``. With ``a = R f1`` and ``b = f2``,
        ``de/dw = (t . a) b - (a . b) t``, ``de/dd = tangents^T (a x b)``,
        ``d(t . a)/dw = a x t`` and ``d(t . a)/dd = tangents^T a``.

        Parameters
        ----------
        parameters : Float64Array
            One pose with shape (12,) and a unit translation.
        rows : Float64Array
            Unit rows with shape (N, 6).
        tangents : Float64Array
            Orthonormal basis of the plane normal to the translation, (3, 2).

        Returns
        -------
        tuple[EpipolarTerms, Float64Array, Float64Array]
            The terms with shape (1, N), and the derivatives of the errors and of
            the traces with shape (N, 5).
        """
        rotation = PoseParameters.rotations(parameters)
        translation = PoseParameters.translations(parameters)
        rotated = rows[:, :3] @ rotation.T
        second = rows[:, 3:]
        normals = LinearAlgebra.cross(rotated, second)
        errors = normals @ translation
        first_cosines = rotated @ translation
        second_cosines = second @ translation
        traces = 2.0 - first_cosines * first_cosines - second_cosines * second_cosines
        error_derivatives = np.empty((len(rows), 5))
        error_derivatives[:, :3] = first_cosines[:, np.newaxis] * second - (
            LinearAlgebra.dot(rotated, second)[:, np.newaxis] * translation
        )
        error_derivatives[:, 3:] = normals @ tangents
        trace_derivatives = np.empty((len(rows), 5))
        trace_derivatives[:, :3] = (-2.0 * first_cosines)[:, np.newaxis] * (
            LinearAlgebra.cross(rotated, translation)
        )
        trace_derivatives[:, 3:] = -2.0 * (
            first_cosines[:, np.newaxis] * (rotated @ tangents)
            + second_cosines[:, np.newaxis] * (second @ tangents)
        )
        terms = cls(
            errors=errors[np.newaxis], traces=np.maximum(traces, 0.0)[np.newaxis]
        )
        return (terms, error_derivatives, trace_derivatives)

    def distances(self, distance: EpipolarDistance) -> Float64Array:
        """
        Return the signed distances (K, N) of one kind, with the sign of the error.

        A row whose distance is undefined, with both rays along the translation,
        gets zero if its error vanishes and an infinite distance otherwise.
        """
        errors = self.errors
        match distance:
            case EpipolarDistance.ANGULAR:
                denominators = 0.5 * (self.traces + self._discriminants())
            case EpipolarDistance.SAMPSON:
                denominators = self.traces - 2.0 * errors * errors
        is_defined = np.greater(denominators, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            quotients = errors / np.sqrt(denominators)
        undefined = np.where(np.equal(errors, 0.0), 0.0, np.copysign(np.inf, errors))
        return np.where(is_defined, quotients, undefined)

    def partials(self, distance: EpipolarDistance) -> tuple[Float64Array, Float64Array]:
        """
        Return the derivatives of the signed distances by the error and by the trace.

        A row whose distance is undefined, with both rays along the translation, gets
        zeros: it says nothing about the pose.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Derivatives with respect to ``e`` and to ``tr``, each (K, N).
        """
        errors = self.errors
        squared = errors * errors
        is_defined = np.greater(self.traces - 2.0 * squared, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            match distance:
                case EpipolarDistance.ANGULAR:
                    discriminants = self._discriminants()
                    # The derivative is singular where the two eigenvalues meet, far
                    # from any inlier; bound it there.
                    safe = np.maximum(discriminants, 1e-8 * self.traces)
                    sums = self.traces + discriminants
                    scales = np.sqrt(2.0 / sums)
                    by_error = scales + 2.0 * squared * scales / (sums * safe)
                    by_trace = -errors * scales / (2.0 * safe)
                case EpipolarDistance.SAMPSON:
                    scales = 1.0 / np.sqrt(self.traces - 2.0 * squared)
                    cubes = scales * scales * scales
                    by_error = scales + 2.0 * squared * cubes
                    by_trace = -0.5 * errors * cubes
        return (
            np.where(is_defined, by_error, 0.0),
            np.where(is_defined, by_trace, 0.0),
        )

    def _discriminants(self) -> Float64Array:
        traces = self.traces
        return np.sqrt(np.maximum(traces * traces - 4.0 * self.errors**2, 0.0))
