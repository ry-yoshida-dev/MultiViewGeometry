from enum import Enum


class EpipolarDistance(Enum):
    """
    Distance of a ray pair to the epipolar constraint of a relative pose.

    Both are angles in radians on the unit sphere and agree to first order in the
    noise; both are computed from the same algebraic error and cost the same.

    Attributes
    ----------
    ANGULAR : EpipolarDistance
        The exact smallest rotation of the two rays onto a common epipolar plane, as
        the root of the summed squared sines (Lee and Civera, 2020). The smallest
        eigenvalue of a 2 x 2 Gram matrix, evaluated in the cancellation-free form
        ``2 e^2 / (tr + sqrt(tr^2 - 4 e^2))``. The default: exact for any error and
        any field of view.
    SAMPSON : EpipolarDistance
        The first-order approximation of the same rotation: the algebraic error
        divided by its gradient with respect to both rays within their tangent
        planes. The classical choice; it departs from the exact rotation as the
        error grows.
    """

    ANGULAR = "angular"
    SAMPSON = "sampson"
