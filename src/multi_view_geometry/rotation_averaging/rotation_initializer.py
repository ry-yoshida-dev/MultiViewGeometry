from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .relative_rotations import RelativeRotations


class RotationInitializer(ABC):
    """Absolute rotations from relative ones without iteration, the start of averaging."""

    @abstractmethod
    def initialize(self, relative: RelativeRotations) -> Float64Array:
        """
        Return absolute rotations consistent with the measurements.

        Parameters
        ----------
        relative : RelativeRotations
            Relative rotations of the camera pairs.

        Returns
        -------
        Float64Array
            Absolute rotations with shape (N, 3, 3): the identity at the smallest
            camera of each connected component, the gauge, and NaN at cameras
            without measurements.
        """
