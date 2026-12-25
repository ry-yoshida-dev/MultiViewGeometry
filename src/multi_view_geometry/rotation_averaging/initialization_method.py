from __future__ import annotations

from enum import Enum

from ..linear_systems import LinearSystemSolver
from .rotation_initializer import RotationInitializer
from .rotation_initializers import (
    ChordalRotationInitializer,
    SpanningTreeRotationInitializer,
)


class RotationInitializationMethod(Enum):
    """
    How rotation averaging gets its starting rotations.

    Attributes
    ----------
    CHORDAL : RotationInitializationMethod
        Linear chordal relaxation: least squares over all 3 x 3 matrices with
        one camera per component fixed, then projection to rotations. Uses every measurement,
        so outliers are averaged down instead of propagated; one sparse 3N x 3N
        solve. The default: on synthetic graphs with 20% outliers the robust
        refinement from it reaches the inlier noise level, where from a spanning
        tree it is often stuck with whole subtrees flipped.
    SPANNING_TREE : RotationInitializationMethod
        Chaining along a maximum-weight spanning tree, GLOMAP's initialization.
        Nearly free, and exact on the tree, but one outlier on the tree corrupts
        its whole subtree; it relies on weights, such as inlier counts, that rank
        outliers last.
    """

    CHORDAL = "chordal"
    SPANNING_TREE = "spanning_tree"

    @property
    def is_linear_solve(self) -> bool:
        """
        Whether the initialization solves a linear system over all cameras.

        Returns
        -------
        bool
            ``True`` only for the chordal relaxation.
        """
        match self:
            case RotationInitializationMethod.CHORDAL:
                return True
            case RotationInitializationMethod.SPANNING_TREE:
                return False

    def build(
        self, is_weighted: bool, linear_solver: LinearSystemSolver
    ) -> RotationInitializer:
        """
        Create the initializer of this method.

        Parameters
        ----------
        is_weighted : bool
            Whether the measurement weights scale squared residuals. The spanning
            tree always maximizes the weights.
        linear_solver : LinearSystemSolver
            Solver of the chordal system.
        """
        match self:
            case RotationInitializationMethod.CHORDAL:
                return ChordalRotationInitializer(
                    is_weighted=is_weighted, linear_solver=linear_solver
                )
            case RotationInitializationMethod.SPANNING_TREE:
                return SpanningTreeRotationInitializer()
