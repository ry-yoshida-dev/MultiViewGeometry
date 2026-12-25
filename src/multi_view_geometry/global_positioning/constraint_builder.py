from __future__ import annotations

from abc import ABC, abstractmethod

from .constraint_graph import ConstraintGraph
from .observation_rays import ObservationRays
from .relative_directions import RelativeDirections


class ConstraintBuilder(ABC):
    """Selection of the measurements that global positioning minimizes over."""

    @property
    @abstractmethod
    def is_directions_required(self) -> bool:
        """Whether relative directions between the cameras are needed."""

    @abstractmethod
    def build(
        self,
        observations: ObservationRays,
        directions: RelativeDirections | None,
        minimum_track_length: int,
    ) -> ConstraintGraph:
        """
        Return the direction graph of the selected measurements.

        Parameters
        ----------
        observations : ObservationRays
            World-frame rays from the cameras toward the points.
        directions : RelativeDirections or None
            World-frame directions between camera centers, if any.
        minimum_track_length : int
            Fewest observations of a point for its rays to take part.

        Raises
        ------
        ValueError
            If directions are required but missing.
        """
