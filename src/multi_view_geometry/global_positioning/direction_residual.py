from __future__ import annotations

from enum import Enum

from .direction_residual_function import DirectionResidualFunction
from .direction_residual_functions import (
    BataDirectionResidualFunction,
    LudDirectionResidualFunction,
)


class DirectionResidual(Enum):
    """
    Form of the residual between a measured direction and two positions.

    Attributes
    ----------
    BATA : DirectionResidual
        :class:`BataDirectionResidualFunction`, ``v − s Δ`` (Zhuang et al.,
        2018), GLOMAP's: its norm is the sine of the angle, whatever the
        distance.
    LUD : DirectionResidual
        :class:`LudDirectionResidualFunction`, ``Δ − s v`` with ``s ≥ 1``
        (Özyeşil and Singer, 2015): convex, but far measurements dominate.
    """

    BATA = "bata"
    LUD = "lud"

    def build(self) -> DirectionResidualFunction:
        """Create the residual function of this form."""
        match self:
            case DirectionResidual.BATA:
                return BataDirectionResidualFunction()
            case DirectionResidual.LUD:
                return LudDirectionResidualFunction()
