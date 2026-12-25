from __future__ import annotations

from enum import Enum


class RejectionScope(Enum):
    """
    What leaves a positioning solve when a point's rays stop being consistent.

    Measured on a ring of 500 cameras with 10 000 points seen through tracks
    of four views, 0.002 radians of noise, and 10 percent random rays, after
    GLOMAP's 100 steps, over three scenes:

    ======  ==================  ===================  ===============  =================
    scope   inlier rays unused  outlier rays kept    points escaped   camera error
                                                     beyond 100 radii median / largest
    ======  ==================  ===================  ===============  =================
    POINT   37 percent          95 to 125 of 4 000   0                0.026-0.034 /
                                                                      0.071-0.100
    RAY     8 percent           14 to 25             37 to 63         0.042-0.053 /
                                                                      0.109-0.197
    ======  ==================  ===================  ===============  =================

    Without rejection the errors were 0.047 and 0.21, and without outliers
    both scopes leave 0.045 and 0.089, with 3 percent of the rays unused, on
    points whose rays spread by less than the minimum angle. Keeping the
    inliers of a contaminated point gives a third more measurements but, on
    these scenes, larger camera errors: a point that slid along its outlier
    before it left starts again from the triangulation of its rays, yet some
    stay far, and the trajectory of the bounded cost changes.

    Attributes
    ----------
    POINT : RejectionScope
        A ray leaves when its realized direction is farther than the maximum
        angle from the measured one, or when the consistent rays of its point
        spread by less than the minimum angle: a point pulled away along an
        outlier ray loses all its rays, since its inliers turn inconsistent
        with it. The default, for the smaller camera errors above.
    RAY : RejectionScope
        A point is judged from its rays, not from where the solve moved it:
        when its rays do not all meet, only the ray that the triangulation of
        the others fits worst leaves, one at a time, and the point moves back
        onto the rays that stay once they meet; a point of two rays that do
        not meet loses both, and one whose remaining rays spread by less than
        the minimum angle loses all.
    """

    POINT = "point"
    RAY = "ray"
