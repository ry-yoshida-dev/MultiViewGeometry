from enum import Enum


class P3PMethod(Enum):
    """
    Algebraic route from three rays and their points to the depths of the points.

    Both return the up to four solutions of the same three law-of-cosines equations,
    whose depths are then refined by Newton's method on those equations.

    Attributes
    ----------
    LAMBDA_TWIST : P3PMethod
        Persson and Nordberg (2018): one real root of a cubic makes a pencil of the
        two scale-free equations degenerate; its eigenvectors split it into two
        planes, each meeting the equations in two depth directions found by a
        quadratic. Only closed-form roots of a cubic and quadratics, no polynomial
        eigenvalue problem, and no solution is lost to a nearly double root. The
        default: the fastest and the most accurate.
    GRUNERT : P3PMethod
        Grunert (1841) in the form of Haralick et al. (1994): a quartic in a depth
        ratio, solved through the eigenvalues of its companion matrix. Nearly
        double roots surface as complex pairs and are polished before they are
        judged, but the quartic is worse conditioned for narrow fields of view.
    """

    LAMBDA_TWIST = "lambda_twist"
    GRUNERT = "grunert"
