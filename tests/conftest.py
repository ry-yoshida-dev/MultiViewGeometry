import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import RotationMatrix, RotationVector


def unit(vectors: Float64Array) -> Float64Array:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def rotation_errors(estimates: Float64Array, truth: Float64Array) -> Float64Array:
    # The Frobenius distance of two rotations is 2 sqrt(2) sin(angle / 2).
    differences = (estimates - truth).reshape(-1, 9)
    sines = np.linalg.norm(differences, axis=-1) / (2.0 * math.sqrt(2.0))
    angles: Float64Array = 2.0 * np.arcsin(np.minimum(sines, 1.0))
    return angles


def random_rotation(generator: np.random.Generator) -> Float64Array:
    return np.asarray(RotationMatrix.random(generator).rotation_matrix, np.float64)


@dataclass(frozen=True)
class TwoViewScene:
    """Points seen by two cameras, with the pose from the first to the second."""

    rotation: Float64Array
    translation: Float64Array
    points: Float64Array

    @property
    def unit_translation(self) -> Float64Array:
        return self.translation / np.linalg.norm(self.translation)

    @property
    def first_rays(self) -> Float64Array:
        return unit(self.points)

    @property
    def second_rays(self) -> Float64Array:
        return unit(self.points @ self.rotation.T + self.translation)


def two_view_scene(
    seed: int,
    count: int = 60,
    is_planar: bool = False,
    is_omnidirectional: bool = False,
) -> TwoViewScene:
    generator = np.random.default_rng(seed)
    rotation = np.asarray(
        RotationVector.from_axis_angle(
            axis=generator.normal(size=3), angle=generator.uniform(0.1, 0.6)
        ).rotation_matrix,
        np.float64,
    )
    center = generator.normal(size=3)
    if is_omnidirectional:
        points = unit(generator.normal(size=(count, 3))) * generator.uniform(
            4.0, 10.0, (count, 1)
        )
    else:
        # About 90 degrees across, as a common camera sees.
        points = generator.uniform([-5.0, -5.0, 5.0], [5.0, 5.0, 11.0], (count, 3))
    if is_planar:
        points[:, 2] = 8.0 + 0.3 * points[:, 0]
    return TwoViewScene(rotation, -rotation @ center, points)


def add_noise(
    rays: Float64Array, sigma: float, generator: np.random.Generator
) -> Float64Array:
    return unit(rays + generator.normal(scale=sigma, size=rays.shape))


def replace_with_outliers(
    rays: Float64Array, ratio: float, generator: np.random.Generator
) -> tuple[Float64Array, BoolArray]:
    is_outlier = generator.random(len(rays)) < ratio
    replaced = rays.copy()
    replaced[is_outlier] = unit(generator.normal(size=(int(is_outlier.sum()), 3)))
    return replaced, is_outlier
