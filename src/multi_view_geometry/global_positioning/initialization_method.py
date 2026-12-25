from __future__ import annotations

from enum import Enum

from ..linear_systems import LinearSystemSolver
from .position_initializer import PositionInitializer
from .position_initializers import (
    LinearPositionInitializer,
    RandomPositionInitializer,
)


class PositionInitializationMethod(Enum):
    """
    How global positioning gets its starting positions.

    Attributes
    ----------
    LINEAR : PositionInitializationMethod
        The ShapeFit objective (Goldstein et al., 2016), BATA's convex "revised
        LUD" initialization: every difference as close as possible to its
        direction's line, at unit mean distance, by a few L1-reweighted linear
        solves. Exact for exact measurements and close for noisy ones, so the
        robust solver converges in a few tens of steps: on a ring of 300 cameras
        where each point is seen by four neighbors it converges in 16 steps,
        where from the random start it has not converged after 300. The
        default.
    RANDOM : PositionInitializationMethod
        Positions uniform in a cube and unit scales: GLOMAP's start. Needs no
        solve, and GLOMAP shows it suffices on photo collections with long
        tracks, but on long sequences seen through short tracks the solver needs
        hundreds of steps to unfold the drawn configuration.
    """

    LINEAR = "linear"
    RANDOM = "random"

    @property
    def is_deterministic(self) -> bool:
        """
        Whether the start depends only on the measurements, not on a seed.

        Returns
        -------
        bool
            ``True`` only for the linear start.
        """
        match self:
            case PositionInitializationMethod.LINEAR:
                return True
            case PositionInitializationMethod.RANDOM:
                return False

    def build(
        self,
        iterations: int,
        extent: float,
        seed: int,
        linear_solver: LinearSystemSolver,
    ) -> PositionInitializer:
        """
        Create the initializer of this method.

        Parameters
        ----------
        iterations : int
            L1 reweightings of the linear start.
        extent : float
            Half-width of the cube of the random start.
        seed : int
            Seed of the random start.
        linear_solver : LinearSystemSolver
            Solver of the linear start.
        """
        match self:
            case PositionInitializationMethod.LINEAR:
                return LinearPositionInitializer(
                    iterations=iterations, linear_solver=linear_solver
                )
            case PositionInitializationMethod.RANDOM:
                return RandomPositionInitializer(extent=extent, seed=seed)
