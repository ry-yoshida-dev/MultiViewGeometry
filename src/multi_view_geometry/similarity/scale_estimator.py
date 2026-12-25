from __future__ import annotations

from enum import Enum


class ScaleEstimator(Enum):
    """
    How the closed-form alignment estimates a free scale.

    Both use the same optimal rotation; they differ in which errors the scale
    balances.

    Attributes
    ----------
    LEAST_SQUARES : ScaleEstimator
        Umeyama (1991): the scale minimizing the weighted squared errors in the
        target frame. The default, and the maximum-likelihood scale when only the
        target positions are noisy, as GPS or control points are.
    SYMMETRIC : ScaleEstimator
        Horn (1987): the ratio of the weighted spreads of target and source. It does
        not depend on the rotation, and aligning target to source gives exactly the
        inverse transform, which suits two equally noisy point sets.
    """

    LEAST_SQUARES = "least_squares"
    SYMMETRIC = "symmetric"

    @property
    def is_inverse_consistent(self) -> bool:
        """
        Whether swapping source and target gives exactly the inverse scale.

        Returns
        -------
        bool
            ``True`` only for the symmetric estimate.
        """
        match self:
            case ScaleEstimator.LEAST_SQUARES:
                return False
            case ScaleEstimator.SYMMETRIC:
                return True
