from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array
from rotation import RotationMatrix

from .world_transformable import WorldTransformable

ORTHOGONALITY_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class Similarity:
    """
    A similarity transform of 3D space, ``x -> scale * rotation @ x + translation``.

    Parameters
    ----------
    scale : float
        Positive scale factor.
    rotation : Float64Array
        Rotation matrix with shape (3, 3).
    translation : Float64Array
        Translation with shape (3,).

    Raises
    ------
    ValueError
        If the scale is not positive and finite, the rotation is not a rotation
        matrix, or the translation is not a finite (3,) vector.
    """

    scale: float
    rotation: Float64Array
    translation: Float64Array

    def __post_init__(self) -> None:
        """Validate the parameters and store read-only copies."""
        if not (np.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"scale must be positive and finite, got {self.scale}")
        rotation = np.array(self.rotation, dtype=np.float64)
        translation = np.array(self.translation, dtype=np.float64)
        RotationMatrix.validate_rotation_matrix_array(
            rotation, atol=ORTHOGONALITY_TOLERANCE
        )
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            raise ValueError(
                f"translation must be a finite (3,) vector, got shape {translation.shape}"
            )
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @classmethod
    def identity(cls) -> Similarity:
        """
        Return the transform that leaves every point in place.

        Returns
        -------
        Similarity
            Unit scale, identity rotation, and zero translation.
        """
        return cls(scale=1.0, rotation=np.eye(3), translation=np.zeros(3))

    @property
    def matrix(self) -> Float64Array:
        """
        Return the transform as a homogeneous matrix.

        Returns
        -------
        Float64Array
            ``[[scale * rotation, translation], [0, 0, 0, 1]]``, shape (4, 4).
        """
        matrix = np.eye(4)
        matrix[:3, :3] = self.scale * self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    @property
    def inverse(self) -> Similarity:
        """
        Return the transform that undoes this one.

        Returns
        -------
        Similarity
            ``x -> rotation.T @ (x - translation) / scale``.
        """
        rotation = self.rotation.T
        return Similarity(
            scale=1.0 / self.scale,
            rotation=rotation,
            translation=-(rotation @ self.translation) / self.scale,
        )

    def apply(self, points: npt.ArrayLike) -> Float64Array:
        """
        Transform points.

        Parameters
        ----------
        points : array_like
            Points with shape (..., 3).

        Returns
        -------
        Float64Array
            Transformed points with the same shape.

        Raises
        ------
        ValueError
            If the last axis of ``points`` does not have length 3.
        """
        values = np.asarray(points, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != 3:
            raise ValueError(f"points must have shape (..., 3), got {values.shape}")
        return self.scale * values @ self.rotation.T + self.translation

    def transform_camera[C: WorldTransformable](self, camera: C) -> C:
        """
        Move cameras along with the world, so they see transformed points as before.

        Parameters
        ----------
        camera : WorldTransformable
            One camera or a batch, or their extrinsics, posed in the source frame of
            this transform.

        Returns
        -------
        WorldTransformable
            The same cameras posed in the target frame.
        """
        return camera.transform_world(self.rotation, self.translation, self.scale)

    def __matmul__(self, other: Similarity) -> Similarity:
        """
        Compose two transforms, applying ``other`` first.

        Parameters
        ----------
        other : Similarity
            The transform applied first.

        Returns
        -------
        Similarity
            ``x -> self.apply(other.apply(x))``.
        """
        return Similarity(
            scale=self.scale * other.scale,
            rotation=self.rotation @ other.rotation,
            translation=self.scale * (self.rotation @ other.translation)
            + self.translation,
        )
