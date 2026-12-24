from enum import Enum


class DerivativeMethod(Enum):
    """
    How the weighted refinement obtains the Jacobians of the residuals.

    Attributes
    ----------
    ANALYTIC : DerivativeMethod
        Closed-form derivatives supplied by the model together with its residuals.
        The default: exact, and as cheap as one residual evaluation.
    CENTRAL_DIFFERENCE : DerivativeMethod
        Central differences of the residuals in local coordinates. Costs two
        residual evaluations per local coordinate and carries a truncation error of
        the order of the squared step; meant to verify the analytic derivatives.
    """

    ANALYTIC = "analytic"
    CENTRAL_DIFFERENCE = "central_difference"
