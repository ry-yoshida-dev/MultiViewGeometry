import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from rotation import ExponentialMap, SpecialOrthogonalAlgebra

from .conftest import unit


def random_rotations(count: int, generator: np.random.Generator) -> Float64Array:
    vectors = unit(generator.normal(size=(count, 3))) * generator.uniform(
        0.0, np.pi, (count, 1)
    )
    return np.asarray(ExponentialMap.to_matrices(vectors), dtype=np.float64)


def camera_pairs(
    count: int, degree: int, generator: np.random.Generator
) -> IntegerArray:
    """Return a ring for connectivity plus random pairs, about ``degree`` per camera."""
    ring = np.stack([np.arange(count), (np.arange(count) + 1) % count], axis=1)
    extra = generator.integers(0, count, (count * degree // 2, 2))
    pairs = np.concatenate([ring, extra])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(np.sort(pairs, axis=1), axis=0)


def relative_rotations(
    rotations: Float64Array,
    pairs: IntegerArray,
    noise: float,
    outlier_ratio: float,
    generator: np.random.Generator,
) -> tuple[Float64Array, BoolArray]:
    """``R_j R_i^T`` perturbed by isotropic noise of RMS angle ``noise``, some replaced."""
    firsts = np.take(rotations, pairs[:, 0], axis=0)
    seconds = np.take(rotations, pairs[:, 1], axis=0)
    matrices = seconds @ np.swapaxes(firsts, -1, -2)
    perturbations = generator.normal(scale=noise / math.sqrt(3.0), size=(len(pairs), 3))
    matrices = ExponentialMap.to_matrices(perturbations) @ matrices
    is_outlier = generator.random(len(pairs)) < outlier_ratio
    matrices[is_outlier] = random_rotations(int(is_outlier.sum()), generator)
    return (np.asarray(matrices, dtype=np.float64), is_outlier)


def rotation_errors(estimates: Float64Array, truth: Float64Array) -> Float64Array:
    """Angles between rotations after the best common change of the world frame."""
    attitude = np.sum(np.swapaxes(estimates, -1, -2) @ truth, axis=0)
    frame = SpecialOrthogonalAlgebra.project_by_svd(attitude)
    differences = np.swapaxes(estimates @ frame, -1, -2) @ truth
    return np.asarray(SpecialOrthogonalAlgebra.angles(differences), dtype=np.float64)


def similarity_errors(estimates: Float64Array, truth: Float64Array) -> Float64Array:
    """Distances after the best similarity, in units of the RMS spread of the truth."""
    centered = _normalized(estimates)
    reference = _normalized(truth)
    left, _, right = np.linalg.svd(np.swapaxes(centered, 0, 1) @ reference)
    sign = 1.0 if np.linalg.det(left @ right) >= 0.0 else -1.0
    signs = np.diag([1.0, 1.0, sign])
    aligned = centered @ (left @ signs @ right)
    return np.asarray(np.linalg.norm(aligned - reference, axis=1), dtype=np.float64)


def _normalized(positions: Float64Array) -> Float64Array:
    # Centroid at the origin, unit RMS distance from it.
    centered = positions - np.mean(positions, axis=0, keepdims=True, dtype=np.float64)
    spread = float(np.linalg.norm(centered)) / math.sqrt(len(centered))
    return np.asarray(centered / spread, dtype=np.float64)


@dataclass(frozen=True)
class PositioningScene:
    """Cameras on a wavy circle and the points they see, with world-frame rays."""

    centers: Float64Array
    points: Float64Array
    camera_indices: IntegerArray
    point_indices: IntegerArray

    @property
    def rays(self) -> Float64Array:
        return unit(self.points[self.point_indices] - self.centers[self.camera_indices])

    def pairs(self, generator: np.random.Generator, degree: int = 8) -> IntegerArray:
        return camera_pairs(len(self.centers), degree, generator)

    def directions(self, pairs: IntegerArray) -> Float64Array:
        return unit(self.centers[pairs[:, 1]] - self.centers[pairs[:, 0]])


def positioning_scene(
    camera_count: int,
    point_count: int,
    generator: np.random.Generator,
    track_length: int = 4,
    is_collinear: bool = False,
) -> PositioningScene:
    """Each point is seen by ``track_length`` consecutive cameras near it."""
    if is_collinear:
        centers = np.column_stack(
            [np.linspace(-10.0, 10.0, camera_count), np.zeros((camera_count, 2))]
        )
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, camera_count, endpoint=False)
        centers = np.column_stack(
            [10.0 * np.cos(angles), 10.0 * np.sin(angles), np.sin(3.0 * angles)]
        )
    firsts = generator.integers(0, camera_count, point_count)
    cameras = (firsts[:, np.newaxis] + np.arange(track_length)) % camera_count
    middle = centers[cameras].mean(axis=1)
    points = middle + generator.normal(scale=3.0, size=(point_count, 3))
    points[:, 2] += 4.0
    return PositioningScene(
        centers=centers,
        points=points,
        camera_indices=cameras.ravel(),
        point_indices=np.repeat(np.arange(point_count), track_length),
    )
