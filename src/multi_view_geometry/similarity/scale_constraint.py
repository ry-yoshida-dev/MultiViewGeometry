from __future__ import annotations

from enum import Enum


class ScaleConstraint(Enum):
    """
    Whether an alignment estimates the scale.

    Attributes
    ----------
    FREE : ScaleConstraint
        The scale is estimated, as for a reconstruction from images alone, whose
        scale is arbitrary. The default.
    FIXED : ScaleConstraint
        A given scale, such as 1 for a reconstruction already in meters from a
        calibrated stereo rig or a previous georeference: a rigid alignment.
    """

    FREE = "free"
    FIXED = "fixed"

    @property
    def degrees_of_freedom(self) -> int:
        """
        Return the number of scale parameters estimated.

        Returns
        -------
        int
            1 or 0.
        """
        match self:
            case ScaleConstraint.FREE:
                return 1
            case ScaleConstraint.FIXED:
                return 0
