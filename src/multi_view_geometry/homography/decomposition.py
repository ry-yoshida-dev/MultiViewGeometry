from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from rotation import RotationMatrix

from ..linear_algebra import LinearAlgebra
from ..pose import Pose
from ..ray_pairs import RayPairs
from .decomposer import HomographyDecomposer
from .decomposers import FaugerasHomographyDecomposer, MalisVargasHomographyDecomposer
from .decomposition_method import HomographyDecompositionMethod
from .matrix import HomographyMatrix
from .planar_pose import PlanarPose
from .planar_poses import PlanarPoses


@dataclass(frozen=True)
class HomographyDecomposition:
    """
    Relative poses and planes from a calibrated homography and the rays it explains.

    A homography of a plane splits into four poses with their normals, two of each
    sign pair; the plane must lie in front of both cameras for the rays that see
    it, which leaves the physically valid ones. A homography whose baseline ratio
    is within the tolerance is a pure rotation: the rotation is its nearest one,
    with no translation and no plane. Pair it with :class:`HomographySolver` and
    its inliers.

    Parameters
    ----------
    method : HomographyDecompositionMethod, default HomographyDecompositionMethod.FAUGERAS
        How the homography is split.
    rotation_tolerance : float, default 1e-3
        Largest :attr:`HomographyMatrix.baseline_ratio`, ``|t| / d``, treated as a
        pure rotation.

    Raises
    ------
    ValueError
        If the tolerance is negative or not finite.
    """

    method: HomographyDecompositionMethod = HomographyDecompositionMethod.FAUGERAS
    rotation_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (
            np.isfinite(self.rotation_tolerance) and self.rotation_tolerance >= 0.0
        ):
            raise ValueError(
                "Invalid rotation tolerance: must be non-negative and finite, got "
                + f"{self.rotation_tolerance}."
            )

    @property
    def decomposer(self) -> HomographyDecomposer:
        """Return the implementation of :attr:`method`."""
        match self.method:
            case HomographyDecompositionMethod.FAUGERAS:
                return FaugerasHomographyDecomposer()
            case HomographyDecompositionMethod.MALIS_VARGAS:
                return MalisVargasHomographyDecomposer()

    def candidates(self, homography: HomographyMatrix) -> PlanarPoses:
        """
        Return all four splits of a homography, valid or not, with K = 1.

        Their normals are arbitrary for a pure rotation.
        """
        return self.decomposer.decompose(homography.matrix[np.newaxis])

    def poses(
        self, homography: HomographyMatrix, pairs: RayPairs
    ) -> tuple[PlanarPose, ...]:
        """
        Return the physically valid poses of a homography, most supported first.

        Every split is scored by the number of ray pairs that see its plane in front
        of both cameras, and the splits with the highest score are returned. Two
        usually remain, the inherent ambiguity of a single plane in two views,
        which a third view or the expected orientation of the plane resolves; they
        coincide only when the translation is along the normal.

        Parameters
        ----------
        homography : HomographyMatrix
            The homography, such as the model of sample consensus.
        pairs : RayPairs
            The ray pairs it explains, such as its inliers.

        Returns
        -------
        tuple[PlanarPose, ...]
            The best-supported splits, or the single pose of a pure rotation;
            empty if no split has a ray pair in front.
        """
        if homography.is_pure_rotation(self.rotation_tolerance):
            return (self._rotation(homography, pairs),)
        candidates = self.candidates(homography)
        rotations = cast(Float64Array, candidates.rotations[0])
        translations = cast(Float64Array, candidates.translations[0])
        normals = cast(Float64Array, candidates.normals[0])
        is_visible = cast(BoolArray, candidates.visible(pairs.first, pairs.second)[0])
        is_finite = np.all(np.isfinite(rotations), axis=(-1, -2))
        is_finite &= np.all(np.isfinite(translations), axis=-1)
        is_finite &= np.all(np.isfinite(normals), axis=-1)
        counts: IntegerArray = np.where(is_finite, np.sum(is_visible, axis=-1), 0)
        best = int(np.max(counts))
        if best == 0:
            return ()
        indices: list[int] = np.flatnonzero(np.equal(counts, best)).tolist()
        return tuple(
            self._planar_pose(
                cast(Float64Array, rotations[index]),
                cast(Float64Array, translations[index]),
                cast(Float64Array, normals[index]),
                best,
            )
            for index in indices
        )

    @staticmethod
    def _planar_pose(
        rotation: Float64Array,
        translation: Float64Array,
        normal: Float64Array,
        visible_count: int,
    ) -> PlanarPose:
        return PlanarPose(
            pose=Pose(
                rotation=RotationMatrix(value=rotation.copy()),
                translation=translation.copy(),
            ),
            normal=normal / LinearAlgebra.norms(normal),
            visible_count=visible_count,
        )

    @staticmethod
    def _rotation(homography: HomographyMatrix, pairs: RayPairs) -> PlanarPose:
        # The rotation nearest to the homography, by its polar decomposition.
        left, _, right = LinearAlgebra.svd(homography.matrix)
        rotation: Float64Array = left @ right
        if float(LinearAlgebra.determinants(rotation)) < 0.0:
            rotation = left @ np.diag([1.0, 1.0, -1.0]) @ right
        forward = LinearAlgebra.dot(pairs.first @ rotation.T, pairs.second)
        return PlanarPose(
            pose=Pose(rotation=RotationMatrix(value=rotation), translation=np.zeros(3)),
            normal=None,
            visible_count=int(np.count_nonzero(np.greater(forward, 0.0))),
        )
