from __future__ import annotations

from typing import Protocol, Self

import numpy.typing as npt


class WorldTransformable(Protocol):
    """
    Anything posed in a world frame that follows a similarity transform of that frame.

    CameraParameter's cameras and extrinsics, single or batched, satisfy it.
    """

    def transform_world(
        self,
        rotation_matrix: npt.ArrayLike,
        translation: npt.ArrayLike,
        scale: float = 1.0,
    ) -> Self:
        """
        Return the object after moving the world by ``x' = scale * Q @ x + d``.

        Parameters
        ----------
        rotation_matrix : array_like
            Rotation Q with shape (3, 3).
        translation : array_like
            Translation d with shape (3,).
        scale : float, default 1.0
            Positive scale factor.

        Returns
        -------
        Self
            The moved object.
        """
        ...
