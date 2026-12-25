from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from rotation import RotationMatrix

from .rotation_constraint import RotationConstraint
from .scale_constraint import ScaleConstraint
from .transform import ORTHOGONALITY_TOLERANCE


def _up() -> Float64Array:
    """Return the up axis of east-north-up frames."""
    return np.array([0.0, 0.0, 1.0])


def _identity() -> Float64Array:
    """Return the identity rotation."""
    return np.eye(3)


@dataclass(frozen=True, eq=False)
class AlignmentConstraints:
    """
    Which similarity transforms an alignment may estimate.

    Parameters
    ----------
    rotation : RotationConstraint, default RotationConstraint.FREE
        Freedom of the rotation.
    scale : ScaleConstraint, default ScaleConstraint.FREE
        Freedom of the scale.
    vertical_axis : Float64Array, default [0, 0, 1]
        Axis of `RotationConstraint.VERTICAL_AXIS`, shared by source and target, of
        any non-zero length: up in east-north-up frames; ``[0, 0, -1]`` or
        ``[0, 0, 1]`` alike in north-east-down frames.
    fixed_rotation : Float64Array, default identity
        Rotation of `RotationConstraint.FIXED`, shape (3, 3).
    fixed_scale : float, default 1.0
        Scale of `ScaleConstraint.FIXED`, positive.

    Raises
    ------
    ValueError
        If the axis is zero or not a finite (3,) vector, the fixed rotation is not a
        rotation matrix, or the fixed scale is not positive and finite.
    """

    rotation: RotationConstraint = RotationConstraint.FREE
    scale: ScaleConstraint = ScaleConstraint.FREE
    vertical_axis: Float64Array = field(default_factory=_up)
    fixed_rotation: Float64Array = field(default_factory=_identity)
    fixed_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate the fixed values and normalize the axis."""
        axis = np.array(self.vertical_axis, dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            raise ValueError(
                f"vertical_axis must be a finite (3,) vector, got shape {axis.shape}"
            )
        length = float(np.linalg.norm(axis))
        if length == 0.0:
            raise ValueError("vertical_axis must not be zero")
        if not (np.isfinite(self.fixed_scale) and self.fixed_scale > 0.0):
            raise ValueError(
                f"fixed_scale must be positive and finite, got {self.fixed_scale}"
            )
        rotation = np.array(self.fixed_rotation, dtype=np.float64)
        RotationMatrix.validate_rotation_matrix_array(
            rotation, atol=ORTHOGONALITY_TOLERANCE
        )
        rotation.setflags(write=False)
        axis = axis / length
        axis.setflags(write=False)
        object.__setattr__(self, "vertical_axis", axis)
        object.__setattr__(self, "fixed_rotation", rotation)

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return the number of parameters estimated, translation included.

        Returns
        -------
        int
            Between 3 and 7.
        """
        return self.rotation.degrees_of_freedom + self.scale.degrees_of_freedom + 3

    @property
    def minimal_sample_size(self) -> int:
        """
        Return the fewest point pairs that determine a transform.

        Returns
        -------
        int
            3 for a free rotation, 2 for a vertical axis or a fixed rotation with a
            free scale, 1 for a fixed rotation and scale.
        """
        match self.rotation:
            case RotationConstraint.FREE:
                return 3
            case RotationConstraint.VERTICAL_AXIS:
                return 2
            case RotationConstraint.FIXED:
                return 1 + self.scale.degrees_of_freedom
