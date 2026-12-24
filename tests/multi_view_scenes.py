import math

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from rotation import ExponentialMap, SpecialOrthogonalMatrix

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
    frame = SpecialOrthogonalMatrix.project_by_svd(attitude)
    differences = np.swapaxes(estimates @ frame, -1, -2) @ truth
    return np.asarray(SpecialOrthogonalMatrix.angles(differences), dtype=np.float64)
