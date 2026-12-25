from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import Float64Array

from .transform import Similarity


@dataclass(frozen=True, eq=False)
class Similarities:
    """
    A batch of similarity transforms, as candidate models of a robust estimation.

    Parameters
    ----------
    scales : Float64Array
        Scale factors, shape (B,).
    rotations : Float64Array
        Rotation matrices, shape (B, 3, 3).
    translations : Float64Array
        Translations, shape (B, 3).

    Raises
    ------
    ValueError
        If the shapes disagree.
    """

    PARAMETER_COUNT: ClassVar[int] = 13

    scales: Float64Array
    rotations: Float64Array
    translations: Float64Array

    def __post_init__(self) -> None:
        """Validate the shapes."""
        count = len(self.scales)
        if (
            self.scales.shape != (count,)
            or self.rotations.shape != (count, 3, 3)
            or self.translations.shape != (count, 3)
        ):
            raise ValueError(
                "scales, rotations, and translations must have shapes (B,), (B, 3, 3), "
                + f"and (B, 3), got {self.scales.shape}, {self.rotations.shape}, "
                + f"and {self.translations.shape}"
            )

    @classmethod
    def from_parameters(cls, parameters: Float64Array) -> Similarities:
        """
        Unpack transforms from rows of parameters.

        Parameters
        ----------
        parameters : Float64Array
            Rows of scale, row-major rotation, and translation, shape (B, 13).

        Returns
        -------
        Similarities
            The transforms.

        Raises
        ------
        ValueError
            If ``parameters`` does not have shape (B, 13).
        """
        if parameters.ndim != 2 or parameters.shape[1] != cls.PARAMETER_COUNT:
            raise ValueError(
                f"parameters must have shape (B, 13), got {parameters.shape}"
            )
        return cls(
            scales=parameters[:, 0].copy(),
            rotations=parameters[:, 1:10].reshape(-1, 3, 3),
            translations=parameters[:, 10:].copy(),
        )

    @classmethod
    def from_similarity(cls, similarity: Similarity) -> Similarities:
        """
        Wrap one transform in a batch.

        Parameters
        ----------
        similarity : Similarity
            The transform.

        Returns
        -------
        Similarities
            A batch of one.
        """
        return cls(
            scales=np.array([similarity.scale]),
            rotations=similarity.rotation[np.newaxis].copy(),
            translations=similarity.translation[np.newaxis].copy(),
        )

    @property
    def count(self) -> int:
        """
        Return the number of transforms.

        Returns
        -------
        int
            B.
        """
        return len(self.scales)

    @property
    def parameters(self) -> Float64Array:
        """
        Return the transforms as rows of parameters.

        Returns
        -------
        Float64Array
            Rows of scale, row-major rotation, and translation, shape (B, 13).
        """
        return np.concatenate(
            [
                self.scales[:, np.newaxis],
                self.rotations.reshape(-1, 9),
                self.translations,
            ],
            axis=1,
        )

    def apply(self, points: Float64Array) -> Float64Array:
        """
        Transform points by every transform.

        Parameters
        ----------
        points : Float64Array
            Points with shape (N, 3).

        Returns
        -------
        Float64Array
            Transformed points, shape (B, N, 3).
        """
        rotated = points[np.newaxis] @ np.swapaxes(self.rotations, 1, 2)
        return (
            self.scales[:, np.newaxis, np.newaxis] * rotated
            + self.translations[:, np.newaxis]
        )

    def apply_each(self, points: Float64Array) -> Float64Array:
        """
        Transform each group of points by its own transform.

        Parameters
        ----------
        points : Float64Array
            One group of points per transform, shape (B, N, 3).

        Returns
        -------
        Float64Array
            Transformed points, shape (B, N, 3).
        """
        rotated = points @ np.swapaxes(self.rotations, 1, 2)
        return (
            self.scales[:, np.newaxis, np.newaxis] * rotated
            + self.translations[:, np.newaxis]
        )

    def similarity(self, index: int) -> Similarity:
        """
        Return one transform of the batch.

        Parameters
        ----------
        index : int
            Position in the batch.

        Returns
        -------
        Similarity
            The transform.
        """
        return Similarity(
            scale=float(self.scales[index : index + 1].reshape(())),
            rotation=self.rotations[index : index + 1].reshape(3, 3),
            translation=self.translations[index : index + 1].reshape(3),
        )
