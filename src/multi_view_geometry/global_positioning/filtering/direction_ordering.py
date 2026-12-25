from __future__ import annotations

from enum import Enum


class DirectionOrdering(Enum):
    """
    How the 1DSfM filter orders the cameras along each projection axis.

    Measured on random graphs of 500 and 2000 cameras of degree 12 and 24
    with 20 and 30 percent of the directions drawn at random, two seeds each,
    48 projections: the order from the true centers keeps 27 percent of the
    outliers and rejects no inlier.

    GREEDY
        Theia's greedy minimum feedback arc set: a camera without incoming
        measurements comes next if there is one, otherwise the one with the
        largest ``(outgoing + 1) / (incoming + 1)`` weight. Kept 44 to 45
        percent of the outliers at degree 12 and 34 percent at degree 24, and
        rejected 14 to 15 percent of the inliers; its time grew 5.6 times from
        500 cameras to 2000.
    LEAST_ABSOLUTE_DEVIATIONS
        The greedy order guided by positions on the axis minimizing
        ``Σ |x_j − x_i − p_ij|`` over the projections ``p_ij``, one least
        absolute deviations problem with a column per axis and one
        factorization for all: among the cameras without incoming
        measurements, and when there is none among all, the one with the
        smallest position comes next. The projections of unit directions are
        not differences of positions, since the baselines differ, so the
        positions alone misorder close cameras, rejecting 13 percent of
        consistent directions without any outlier; the greedy rule keeps any
        acyclic orientation exact. Kept 34 to 37 percent of the outliers at
        degree 12 and 28 to 30 percent at degree 24, and rejected 12 to 13 and
        7 to 8 percent of the inliers, in 3.7 times the greedy order's time at
        500 cameras.
    """

    GREEDY = "greedy"
    LEAST_ABSOLUTE_DEVIATIONS = "least_absolute_deviations"
