from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import RotationMatrix, RotationVector

from ..linear_algebra import LinearAlgebra
from .constraints import AlignmentConstraints
from .rotation_constraint import RotationConstraint
from .scale_constraint import ScaleConstraint


@dataclass(frozen=True, eq=False)
class SimilarityLinearization:
    """
    First-order model of the errors of point pairs around a similarity transform.

    The errors ``eᵢ = s R xᵢ + t − yᵢ`` are linearized in the free parameters of
    `AlignmentConstraints`, in this order: the rotation increment ``δ`` applied on
    the left (``R ← exp(δ) R``; three components when free, one angle about the
    vertical axis when constrained to it), the logarithmic scale increment
    (``s ← s·exp(σ)``), and the translation increment, always present.

    Parameters
    ----------
    jacobians : Float64Array
        Derivatives of each error by the free parameters, shape (N, 3, P).
    residuals : Float64Array
        Errors of the pairs, shape (N, 3).
    information : Float64Array
        Information matrices of the targets, shape (N, 3, 3).
    """

    jacobians: Float64Array
    residuals: Float64Array
    information: Float64Array

    @classmethod
    def at(
        cls,
        source: Float64Array,
        target: Float64Array,
        information: Float64Array,
        rotation: Float64Array,
        scale: float,
        translation: Float64Array,
        constraints: AlignmentConstraints,
    ) -> SimilarityLinearization:
        """
        Linearize the errors of pairs around a transform.

        Parameters
        ----------
        source : Float64Array
            Source points, shape (N, 3).
        target : Float64Array
            Target points, shape (N, 3).
        information : Float64Array
            Information matrices of the targets, shape (N, 3, 3).
        rotation : Float64Array
            Rotation matrix of the transform, shape (3, 3).
        scale : float
            Scale of the transform.
        translation : Float64Array
            Translation of the transform, shape (3,).
        constraints : AlignmentConstraints
            Which parameters are free.

        Returns
        -------
        SimilarityLinearization
            Jacobians and residuals at the transform.
        """
        rotated = scale * source @ rotation.T
        residuals = rotated + translation - target
        return cls(cls.jacobians_at(rotated, constraints), residuals, information)

    @staticmethod
    def jacobians_at(
        rotated: Float64Array, constraints: AlignmentConstraints
    ) -> Float64Array:
        """
        Return the derivatives of the errors of pairs by the free parameters.

        Parameters
        ----------
        rotated : Float64Array
            Source points rotated and scaled by the transform, ``s R xᵢ``, shape
            (..., 3).
        constraints : AlignmentConstraints
            Which parameters are free.

        Returns
        -------
        Float64Array
            Jacobians in the order of the free parameters, shape (..., 3, P).
        """
        columns: list[Float64Array] = []
        match constraints.rotation:
            case RotationConstraint.FREE:
                columns.append(-LinearAlgebra.cross_matrices(rotated))
            case RotationConstraint.VERTICAL_AXIS:
                columns.append(
                    np.cross(constraints.vertical_axis, rotated)[..., np.newaxis]
                )
            case RotationConstraint.FIXED:
                pass
        match constraints.scale:
            case ScaleConstraint.FREE:
                columns.append(rotated[..., np.newaxis])
            case ScaleConstraint.FIXED:
                pass
        columns.append(np.broadcast_to(np.eye(3), (*rotated.shape[:-1], 3, 3)))
        return np.concatenate(columns, axis=-1)

    @staticmethod
    def updated(
        rotation: Float64Array,
        scale: float,
        translation: Float64Array,
        step: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[Float64Array, float, Float64Array]:
        """
        Apply an increment of the free parameters to a transform.

        Parameters
        ----------
        rotation : Float64Array
            Rotation matrix, shape (3, 3).
        scale : float
            Scale.
        translation : Float64Array
            Translation, shape (3,).
        step : Float64Array
            Increment in the order of the Jacobian columns, shape (P,).
        constraints : AlignmentConstraints
            Which parameters are free.

        Returns
        -------
        tuple[Float64Array, float, Float64Array]
            The rotation, scale, and translation after the increment.
        """
        index = 0
        match constraints.rotation:
            case RotationConstraint.FREE:
                rotation_vector = step[:3]
                index = 3
            case RotationConstraint.VERTICAL_AXIS:
                rotation_vector = constraints.vertical_axis * step[:1]
                index = 1
            case RotationConstraint.FIXED:
                rotation_vector = np.zeros(3)
        increment = RotationMatrix.from_rotation(
            RotationVector(value=rotation_vector)
        ).value
        match constraints.scale:
            case ScaleConstraint.FREE:
                scale = scale * float(np.exp(step[index : index + 1]).reshape(()))
            case ScaleConstraint.FIXED:
                pass
        return increment @ rotation, scale, translation + step[-3:]

    @cached_property
    def weighted_jacobians(self) -> Float64Array:
        """
        Return ``Jᵢᵀ Ωᵢ`` of every pair, shared by the normal matrix and the gradient.

        Returns
        -------
        Float64Array
            Shape (N, P, 3).
        """
        return np.swapaxes(self.jacobians, 1, 2) @ self.information

    @cached_property
    def normal(self) -> Float64Array:
        """
        Return the normal matrix ``Σ Jᵢᵀ Ωᵢ Jᵢ``.

        Returns
        -------
        Float64Array
            Shape (P, P).
        """
        return np.sum(self.weighted_jacobians @ self.jacobians, axis=0)

    @cached_property
    def gradient(self) -> Float64Array:
        """
        Return the gradient ``Σ Jᵢᵀ Ωᵢ eᵢ`` of half the cost.

        Returns
        -------
        Float64Array
            Shape (P,).
        """
        return np.sum(
            self.weighted_jacobians @ self.residuals[:, :, np.newaxis], axis=0
        )[:, 0]

    def equilibrated_normal(
        self, condition_limit: float
    ) -> tuple[Float64Array, Float64Array] | None:
        """
        Return the Jacobi-equilibrated normal matrix when it is well conditioned.

        Scaling by the inverse square root of the diagonal removes the disparity of
        units between rotation, scale, and translation, so the condition number
        measures only how nearly the parameters depend on each other.

        Parameters
        ----------
        condition_limit : float
            Largest condition number of the equilibrated matrix.

        Returns
        -------
        tuple[Float64Array, Float64Array] | None
            The scaling ``D`` (P,) and the matrix ``D N D`` (P, P), or ``None`` when a
            parameter is unobserved or the condition number exceeds the limit.
        """
        normal = self.normal
        if not bool(self.is_determined(normal, condition_limit)):
            return None
        scaling = 1.0 / np.sqrt(np.diagonal(normal))
        return scaling, scaling[:, np.newaxis] * normal * scaling

    @staticmethod
    def is_determined(normals: Float64Array, condition_limit: float) -> BoolArray:
        """
        Whether normal matrices determine every parameter after Jacobi equilibration.

        Parameters
        ----------
        normals : Float64Array
            Normal matrices ``Σ Jᵢᵀ Ωᵢ Jᵢ``, shape (..., P, P).
        condition_limit : float
            Largest condition number of an equilibrated matrix.

        Returns
        -------
        BoolArray
            ``True`` where every parameter is observed and the condition number of
            the equilibrated matrix is within the limit, shape (...).
        """
        diagonal = np.diagonal(normals, axis1=-2, axis2=-1)
        is_observed = np.all(diagonal > 0.0, axis=-1)
        scaling = 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0))
        equilibrated = (
            scaling[..., :, np.newaxis] * normals * scaling[..., np.newaxis, :]
        )
        eigenvalues = np.linalg.eigvalsh(equilibrated)
        return is_observed & (
            eigenvalues[..., 0] * condition_limit > eigenvalues[..., -1]
        )

    def covariance(self, condition_limit: float = 1e12) -> Float64Array | None:
        """
        Return the covariance of the free parameters implied by the information.

        Parameters
        ----------
        condition_limit : float, default 1e12
            Largest condition number of the equilibrated normal matrix.

        Returns
        -------
        Float64Array | None
            ``N⁻¹``, shape (P, P), or ``None`` when the parameters are not
            determined.
        """
        system = self.equilibrated_normal(condition_limit)
        if system is None:
            return None
        scaling, equilibrated = system
        inverse = np.linalg.inv(equilibrated)
        return scaling[:, np.newaxis] * inverse * scaling
