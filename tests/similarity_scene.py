from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from rotation import RotationMatrix

from multi_view_geometry import PointCorrespondences, Similarity


@dataclass(frozen=True)
class SimilarityScene:
    """Source points, a true similarity, and noisy targets with known information."""

    truth: Similarity
    source: Float64Array
    target: Float64Array
    information: Float64Array

    @classmethod
    def generate(
        cls,
        count: int,
        seed: int = 0,
        horizontal_sigma: float = 0.0,
        vertical_sigma: float = 0.0,
        offset: float = 0.0,
        is_yaw_only: bool = False,
    ) -> SimilarityScene:
        generator = np.random.default_rng(seed)
        if is_yaw_only:
            angle = generator.uniform(-np.pi, np.pi)
            rotation = np.array(
                [
                    [np.cos(angle), -np.sin(angle), 0.0],
                    [np.sin(angle), np.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
        else:
            rotation = np.asarray(
                RotationMatrix.random(generator).value, dtype=np.float64
            )
        truth = Similarity(
            scale=float(generator.uniform(0.5, 20.0)),
            rotation=rotation,
            translation=generator.normal(scale=100.0, size=3) + offset,
        )
        source = generator.normal(scale=10.0, size=(count, 3))
        sigmas = np.array([horizontal_sigma, horizontal_sigma, vertical_sigma])
        target = truth.apply(source) + generator.normal(size=(count, 3)) * sigmas
        with np.errstate(divide="ignore"):
            precision = np.where(
                sigmas > 0.0, 1.0 / np.maximum(sigmas, 1e-300) ** 2, 1.0
            )
        information = np.broadcast_to(np.diag(precision), (count, 3, 3)).copy()
        return cls(truth, source, target, information)

    @property
    def correspondences(self) -> PointCorrespondences:
        return PointCorrespondences(self.source, self.target, self.information)

    def cost(self, similarity: Similarity) -> float:
        errors = similarity.apply(self.source) - self.target
        return float(
            np.sum(errors * (self.information @ errors[:, :, np.newaxis])[:, :, 0])
        )
