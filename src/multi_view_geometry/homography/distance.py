from enum import Enum


class HomographyDistance(Enum):
    """
    Distance of a ray pair to a homography, an angle in radians on the unit sphere.

    Both measure the error of the second ray against the first ray mapped by the
    homography, so both have two degrees of freedom and reach large values for a
    ray mapped behind the camera. They differ in where they place the noise.

    Attributes
    ----------
    SAMPSON : HomographyDistance
        The smallest rotation of both rays, to first order, that makes them agree
        with the homography (Sampson): the geodesic transfer error in the second
        view, whitened by its first-order covariance under unit isotropic noise on
        both rays, ``I + A A^T`` up to the curvature of the sphere, where ``A`` is
        the local linear map of the homography between the tangent planes. Under
        isotropic angular noise of standard deviation ``s`` on every ray it is
        ``s`` times a chi variable with two degrees of freedom, like the angular
        epipolar distance, so one threshold serves both models. The default: the
        first-order maximum-likelihood distance for noise in both views.
    TRANSFER : HomographyDistance
        The exact angle between the second ray and the first ray mapped by the
        homography, the one-sided transfer error. Cheaper, and exact for any
        error, but it assumes the first ray is noise-free: with noise on both rays
        it is inflated by the magnification of the homography, by about sqrt(2)
        for a rotation.
    """

    SAMPSON = "sampson"
    TRANSFER = "transfer"
