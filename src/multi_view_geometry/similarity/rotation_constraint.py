from __future__ import annotations

from enum import Enum


class RotationConstraint(Enum):
    """
    Which rotations an alignment may use.

    Attributes
    ----------
    FREE : RotationConstraint
        Any rotation, three degrees of freedom. The default.
    VERTICAL_AXIS : RotationConstraint
        Rotations about the vertical axis only, one degree of freedom, for a source
        that is already levelled, such as a reconstruction whose up direction comes
        from gravity or from a previous georeference. Two points determine it, and
        tilt errors in the source cannot leak into the target.
    FIXED : RotationConstraint
        A given rotation, no degree of freedom: only the scale and the translation
        are estimated, as when the orientation is known from an inertial unit.
    """

    FREE = "free"
    VERTICAL_AXIS = "vertical_axis"
    FIXED = "fixed"

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return the number of rotation parameters estimated.

        Returns
        -------
        int
            3, 1, or 0.
        """
        match self:
            case RotationConstraint.FREE:
                return 3
            case RotationConstraint.VERTICAL_AXIS:
                return 1
            case RotationConstraint.FIXED:
                return 0
