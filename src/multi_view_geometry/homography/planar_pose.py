from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..pose import Pose


@dataclass(frozen=True, eq=False)
class PlanarPose:
    """
    A relative pose split from a homography, with the plane it was observed on.

    Parameters
    ----------
    pose : Pose
        The transform ``X -> R X + t`` from the first camera's frame to the
        second's, with the translation in units of the distance of the plane from
        the first camera; zero for a pure rotation.
    normal : array_like or None
        Unit normal ``n`` of the plane ``n . X = d``, ``d > 0``, in the first
        camera's frame, pointing away from the camera; None for a pure rotation,
        which leaves the plane undetermined.
    visible_count : int
        Number of the ray pairs used to select the pose that see the plane in front
        of both cameras, or that the rotation maps forward for a pure rotation.

    Raises
    ------
    ValueError
        If the normal does not have shape (3,) or is not a finite unit vector, or
        the count is negative.
    """

    pose: Pose
    normal: Float64Array | None
    visible_count: int

    def __post_init__(self) -> None:
        """Validate the normal and the count, and store a read-only normal."""
        if self.visible_count < 0:
            raise ValueError(
                f"Invalid visible count: must not be negative, got {self.visible_count}."
            )
        if self.normal is None:
            return
        normal = np.array(self.normal, dtype=np.float64, copy=True)
        if normal.shape != (3,):
            raise ValueError(
                f"Invalid normal: must have shape (3,), got shape {normal.shape}."
            )
        if not (
            np.all(np.isfinite(normal)) and abs(np.linalg.norm(normal) - 1.0) < 1e-9
        ):
            raise ValueError("Invalid normal: must be a finite unit vector.")
        normal.setflags(write=False)
        object.__setattr__(self, "normal", normal)

    @property
    def is_pure_rotation(self) -> bool:
        """Whether the cameras share their center, so that no plane is determined."""
        return self.normal is None
