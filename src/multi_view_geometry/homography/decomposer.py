from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .planar_poses import PlanarPoses


class HomographyDecomposer(ABC):
    """Split calibrated homographies into their relative poses and plane normals."""

    @abstractmethod
    def decompose(self, matrices: Float64Array) -> PlanarPoses:
        """
        Return the four splits ``H = R + t n^T`` of each oriented homography.

        Parameters
        ----------
        matrices : Float64Array
            Homographies with shape (K, 3, 3), of any positive scale, oriented so
            that they map rays forward. Pure rotations, whose normals are
            undetermined, are recognized by their baseline ratio beforehand.

        Returns
        -------
        PlanarPoses
            K sets of four splits, not finite where the method gives none.
        """
