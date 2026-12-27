from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array
from rotation import RotationMatrix

from .direction_normalizer import DirectionNormalizer
from .pose_parameters import PoseParameters


@dataclass(frozen=True, eq=False)
class Pose:
    """
    Rigid transform ``x -> R @ x + t`` from a source frame to a target frame.

    An absolute pose maps world points into the camera frame. A relative pose maps
    the first camera's frame into the second's, with a unit translation because two
    views do not fix the scale.

    Parameters
    ----------
    rotation : RotationMatrix
        Rotation R.
    translation : array_like
        Translation t with shape (3,).

    Raises
    ------
    ValueError
        If the translation does not have shape (3,) or is not finite.
    """

    rotation: RotationMatrix
    translation: Float64Array

    def __post_init__(self) -> None:
        """Validate the translation and store a read-only copy."""
        translation = np.array(self.translation, dtype=np.float64, copy=True)
        if translation.shape != (3,):
            raise ValueError(
                f"Invalid translation: must have shape (3,), got shape {translation.shape}."
            )
        if not np.all(np.isfinite(translation)):
            raise ValueError("Invalid translation: must be finite.")
        translation.setflags(write=False)
        object.__setattr__(self, "translation", translation)

    @classmethod
    def from_parameters(cls, parameters: Float64Array) -> Pose:
        """Create a pose from a parameter row ``[R.ravel(), t]`` with shape (12,)."""
        return cls(
            rotation=RotationMatrix(value=PoseParameters.rotations(parameters).copy()),
            translation=PoseParameters.translations(parameters).copy(),
        )

    @property
    def rotation_matrix(self) -> Float64Array:
        """Return R with shape (3, 3)."""
        return np.asarray(self.rotation.rotation_matrix, dtype=np.float64)

    @property
    def parameters(self) -> Float64Array:
        """Return the parameter row ``[R.ravel(), t]`` with shape (12,)."""
        return PoseParameters.pack(self.rotation_matrix, self.translation)

    @property
    def center(self) -> Float64Array:
        """Return the origin of the target frame in source coordinates, ``-R.T @ t``."""
        return -(self.rotation_matrix.T @ self.translation)

    @property
    def inverse(self) -> Pose:
        """Return the transform from the target frame back to the source frame."""
        return Pose(
            rotation=RotationMatrix(value=self.rotation_matrix.T.copy()),
            translation=self.center,
        )

    def apply(self, points: npt.ArrayLike) -> Float64Array:
        """
        Transform points with shape (N, 3) into the target frame.

        Raises
        ------
        ValueError
            If the points do not have shape (N, 3) or are not finite.
        """
        array = DirectionNormalizer.vectors(points, "points")
        return array @ self.rotation_matrix.T + self.translation
