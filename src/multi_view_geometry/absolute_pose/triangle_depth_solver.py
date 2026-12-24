from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .sample_triangles import SampleTriangles


class TriangleDepthSolver(ABC):
    """Candidate depths of a triangle's vertices along the three rays that see them."""

    @abstractmethod
    def depths(self, triangles: SampleTriangles) -> Float64Array:
        """
        Return up to four candidate depth triples per triangle.

        Parameters
        ----------
        triangles : SampleTriangles
            B triangles.

        Returns
        -------
        Float64Array
            Depths with shape (B, 4, 3), not finite for missing candidates. The
            candidates are starting points: they are refined and verified afterwards.
        """
