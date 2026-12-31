from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import Float64Array, IntegerArray

from ..linear_algebra import LinearAlgebra

# Largest number of Gram entries formed at once by :meth:`RayGroups.largest_angles`.
_GRAM_BUDGET = 1 << 22


@dataclass(frozen=True, eq=False)
class RayGroups:
    """
    Rays grouped by the point they observe, for per-point sums and comparisons.

    The rays are visited in the order that makes every group contiguous, so a sum
    over each group is a single ``np.add.reduceat``.

    Attributes
    ----------
    order : IntegerArray
        Ray indices sorted by group, (O,).
    starts : IntegerArray
        Position in ``order`` of the first ray of each group, (M,).
    counts : IntegerArray
        Number of rays of each group, (M,).
    """

    order: IntegerArray
    starts: IntegerArray
    counts: IntegerArray

    @classmethod
    def from_indices(cls, indices: IntegerArray, count: int) -> RayGroups:
        """Group rays by their non-negative group indices (O,) below ``count``."""
        if indices.size == 0 or bool(np.all(indices[1:] >= indices[:-1])):
            order = np.arange(len(indices))
        else:
            order = np.argsort(indices, kind="stable")
        counts = np.bincount(indices, minlength=count)
        starts = np.cumsum(counts) - counts
        return cls(order=order, starts=starts, counts=counts)

    @classmethod
    def from_point_indices(
        cls, point_indices: npt.ArrayLike, ray_count: int, point_count: int | None
    ) -> RayGroups:
        """
        Group rays by the point each observes, validating the indices.

        Parameters
        ----------
        point_indices : array_like
            Point of each ray, with shape (O,).
        ray_count : int
            Number of rays O.
        point_count : int or None
            Number of points M, or None for the largest index plus one.

        Raises
        ------
        ValueError
            If the indices do not have shape (O,), are not non-negative integers,
            or reach the point count.
        """
        indices = np.asarray(point_indices)
        if indices.shape != (ray_count,):
            raise ValueError(
                f"Invalid point indices: must have shape ({ray_count},), got shape {indices.shape}."
            )
        if indices.size > 0 and not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Invalid point indices: must be integers.")
        indices = indices.astype(np.int64)
        count = (
            point_count
            if point_count is not None
            else (int(np.max(indices)) + 1 if indices.size > 0 else 0)
        )
        if np.any(np.less(indices, 0)) or np.any(np.greater_equal(indices, count)):
            raise ValueError(f"Invalid point indices: must lie in [0, {count}).")
        return cls.from_indices(indices, count)

    @classmethod
    def single(cls, ray_count: int) -> RayGroups:
        """Return one group of all ``ray_count`` rays."""
        return cls(
            order=np.arange(ray_count),
            starts=np.zeros(1, dtype=np.int64),
            counts=np.full(1, ray_count, dtype=np.int64),
        )

    @property
    def count(self) -> int:
        """Return the number of groups M."""
        return len(self.counts)

    @property
    def group_indices(self) -> IntegerArray:
        """Return the group of each ray, in the original order, (O,)."""
        groups = np.empty(len(self.order), dtype=np.int64)
        groups[self.order] = np.repeat(np.arange(self.count), self.counts)
        return groups

    def sums(self, values: Float64Array) -> Float64Array:
        """
        Sum per-ray values (O, W), in the original ray order, over each group.

        Returns
        -------
        Float64Array
            Sums with shape (M, W), zero for empty groups.
        """
        sums = np.zeros((self.count, values.shape[-1]))
        is_filled = np.greater(self.counts, 0)
        if bool(np.any(is_filled)):
            sums[is_filled] = np.add.reduceat(
                values[self.order], self.starts[is_filled], axis=0
            )
        return sums

    def largest_angles(self, directions: Float64Array) -> Float64Array:
        """
        Return the largest angle between two unit directions of each group, (M,).

        Groups are padded to the next power of two by repeating their last
        direction and compared through batched Gram matrices, in chunks that bound
        the memory, so long tracks cost matrix products instead of a list of all
        pairs. The angle of the most distant pair is evaluated in the chord form,
        exact for small angles. Directions that are not finite are ignored only if
        a group has no finite pair, which gives zero.

        Parameters
        ----------
        directions : Float64Array
            Unit directions with shape (O, 3), in the original ray order.
        """
        angles = np.zeros(self.count)
        sorted_directions = directions[self.order]
        is_pair = np.greater_equal(self.counts, 2)
        groups = np.flatnonzero(is_pair)
        if len(groups) == 0:
            return angles
        sizes = 1 << np.ceil(np.log2(self.counts[groups])).astype(np.int64)
        unique_sizes = cast(list[int], np.unique(sizes).tolist())
        for size in unique_sizes:
            members = groups[sizes == size]
            chunk = max(1, _GRAM_BUDGET // (size * size))
            for begin in range(0, len(members), chunk):
                block = members[begin : begin + chunk]
                offsets = np.minimum(
                    np.arange(size), self.counts[block, np.newaxis] - 1
                )
                block_directions = sorted_directions[
                    self.starts[block, np.newaxis] + offsets
                ]
                cosines = block_directions @ np.swapaxes(block_directions, -1, -2)
                cosines = np.where(np.isfinite(cosines), cosines, np.inf)
                flat = np.argmin(cosines.reshape(len(block), -1), axis=-1)
                rows = np.arange(len(block))
                chords = LinearAlgebra.norms(
                    block_directions[rows, flat // size]
                    - block_directions[rows, flat % size]
                )
                values = 2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))
                angles[block] = np.where(np.isfinite(values), values, 0.0)
        return angles
