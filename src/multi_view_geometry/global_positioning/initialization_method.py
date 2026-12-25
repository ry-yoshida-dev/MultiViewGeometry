from __future__ import annotations

from enum import Enum

from .position_initializer import PositionInitializer
from .position_initializers import (
    LinearPositionInitializer,
    RandomPositionInitializer,
)


class PositionInitializationMethod(Enum):
    """
    How global positioning gets its starting positions.

    A warm start from given centers, :class:`WarmStartPositionInitializer`,
    needs data and is created directly.

    Attributes
    ----------
    LINEAR : PositionInitializationMethod
        :class:`LinearPositionInitializer`: the ShapeFit objective (Goldstein
        et al., 2016), BATA's convex "revised LUD" initialization, by a few
        L1-reweighted linear solves. Exact for exact measurements and close for
        noisy ones, so the robust solver converges in a few tens of steps: on a
        ring of 300 cameras where each point is seen by four neighbors it
        converges in 16 steps, where from the random start it has not converged
        after 300. The default.
    RANDOM : PositionInitializationMethod
        :class:`RandomPositionInitializer`: positions uniform in a cube and unit
        scales, GLOMAP's start. Needs no solve, and GLOMAP shows it suffices on
        photo collections with long tracks, but on long sequences seen through
        short tracks the solver needs hundreds of steps to unfold the drawn
        configuration.
    """

    LINEAR = "linear"
    RANDOM = "random"

    def build(self) -> PositionInitializer:
        """Create the initializer of this method with its default settings."""
        match self:
            case PositionInitializationMethod.LINEAR:
                return LinearPositionInitializer()
            case PositionInitializationMethod.RANDOM:
                return RandomPositionInitializer()
