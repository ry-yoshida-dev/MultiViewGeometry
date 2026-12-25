from __future__ import annotations

import math
from abc import ABC
from dataclasses import dataclass

from .robust_kernel import RobustKernel


@dataclass(frozen=True)
class ScaledRobustKernel(RobustKernel, ABC):
    """
    Robust kernel with a width c beyond which residuals count as outliers.

    Parameters
    ----------
    scale : float
        Positive width c, in the units of the residual.

    Raises
    ------
    ValueError
        If the width is not positive and finite.
    """

    scale: float

    def __post_init__(self) -> None:
        """Validate the width."""
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(
                f"Invalid scale: must be positive and finite, got {self.scale}."
            )
