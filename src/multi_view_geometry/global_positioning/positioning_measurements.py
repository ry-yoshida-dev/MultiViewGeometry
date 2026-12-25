from __future__ import annotations

from enum import Enum

from .constraint_builder import ConstraintBuilder
from .constraint_builders import (
    CameraConstraintBuilder,
    PointAndCameraConstraintBuilder,
    PointConstraintBuilder,
)


class PositioningMeasurements(Enum):
    """
    Which measurements global positioning minimizes over, GLOMAP's ``ConstraintType``.

    Attributes
    ----------
    POINTS : PositioningMeasurements
        :class:`PointConstraintBuilder`: the rays toward the points, cameras
        and points solved together (Pan et al., "Global Structure-from-Motion
        Revisited", ECCV 2024). Robust to motion along a line and to wrong
        relative translations; costs grow with the observations. GLOMAP's
        only supported choice, and the default.
    CAMERAS : PositioningMeasurements
        :class:`CameraConstraintBuilder`: the relative directions between
        cameras, translation averaging, then triangulation of the points.
    POINTS_AND_CAMERAS : PositioningMeasurements
        :class:`PointAndCameraConstraintBuilder`: both together, the point rays
        balanced against the directions.
    """

    POINTS = "points"
    CAMERAS = "cameras"
    POINTS_AND_CAMERAS = "points_and_cameras"

    def build(self) -> ConstraintBuilder:
        """Create the constraint builder of this choice with its default settings."""
        match self:
            case PositioningMeasurements.POINTS:
                return PointConstraintBuilder()
            case PositioningMeasurements.CAMERAS:
                return CameraConstraintBuilder()
            case PositioningMeasurements.POINTS_AND_CAMERAS:
                return PointAndCameraConstraintBuilder()
