from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array


@dataclass(frozen=True, eq=False)
class FocalCalibrationResult:
    """
    Focal lengths refined against fundamental matrices, with how well the pairs agree.

    Parameters
    ----------
    focals : Float64Array
        Focal length of each camera in pixels, (C,): refined where
        ``is_refined``, the given one elsewhere.
    is_refined : BoolArray
        Whether each camera's focal length was refined, (C,): it was free, in
        a pair, its refinement stayed within the allowed ratio of the given
        value, and the pairs determined it within the allowed uncertainty.
    uncertainties : Float64Array
        Standard deviation of each free camera's refined focal length relative
        to it, from the Gauss-Newton covariance of the robust problem, (C,);
        infinite for cameras that the pairs leave undetermined, and NaN for
        cameras that were not free.
    pair_residuals : Float64Array
        The two residuals of each pair at the returned focal lengths, (P, 2).
    is_pair_consistent : BoolArray
        Whether the norm of each pair's residuals is at most the maximum, (P,).
    is_converged : bool
        Whether a tolerance stopped the solver rather than its iteration limit.
    """

    focals: Float64Array
    is_refined: BoolArray
    uncertainties: Float64Array
    pair_residuals: Float64Array
    is_pair_consistent: BoolArray
    is_converged: bool
