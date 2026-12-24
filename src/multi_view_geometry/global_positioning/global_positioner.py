from __future__ import annotations

from abc import ABC, abstractmethod

from .observation_rays import ObservationRays
from .relative_directions import RelativeDirections
from .result import GlobalPositions


class GlobalPositioner(ABC):
    """Camera centers and points from directions, given the camera rotations."""

    @abstractmethod
    def position(
        self,
        observations: ObservationRays | None = None,
        directions: RelativeDirections | None = None,
    ) -> GlobalPositions:
        """
        Position the cameras and points.

        Parameters
        ----------
        observations : ObservationRays, optional
            World-frame rays from the cameras toward the points.
        directions : RelativeDirections, optional
            World-frame directions between camera centers.

        Returns
        -------
        GlobalPositions
            Centers and points, each component in its own similarity gauge.

        Raises
        ------
        ValueError
            If the method needs an input that is missing, or the camera counts of
            the inputs differ.
        """
