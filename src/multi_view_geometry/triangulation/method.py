from enum import Enum


class TriangulationMethod(Enum):
    """
    Which point a set of rays is triangulated to.

    Attributes
    ----------
    MIDPOINT : TriangulationMethod
        The point closest to the rays in the least-squares sense: for two rays the
        midpoint of their common perpendicular. One linear solve, but it weighs the
        distance to a far camera's ray like that to a near one's, so it is biased
        toward the far cameras and its angular errors are unbalanced.
    INVERSE_DEPTH_WEIGHTED_MIDPOINT : TriangulationMethod
        Lee and Civera (2019): for two rays the closest points averaged with weights
        inversely proportional to their depths, which gives both rays the same
        angular error. For more rays the squared distances weighted by inverse
        depth, re-solved as the depths change, which reduces to it for two.
        Nearly as accurate as the optimum at the cost of a few linear solves.
    OPTIMAL_ANGULAR : TriangulationMethod
        The point minimizing the summed squared angular errors of the rays, the
        maximum-likelihood point under isotropic noise on the sphere. For two rays
        the closed form of Lee and Civera (2019): the smallest rotation of both rays
        onto a common epipolar plane, after which they intersect. For more rays
        Gauss-Newton on the chord residuals from the inverse-depth-weighted point.
        The default: exact, and as cheap as the weighted midpoint for two rays.
    """

    MIDPOINT = "midpoint"
    INVERSE_DEPTH_WEIGHTED_MIDPOINT = "inverse_depth_weighted_midpoint"
    OPTIMAL_ANGULAR = "optimal_angular"

    @property
    def is_iterative(self) -> bool:
        """
        Whether the point of more than two rays takes several linear solves.

        Returns
        -------
        bool
            ``False`` only for the midpoint.
        """
        return self is not TriangulationMethod.MIDPOINT
