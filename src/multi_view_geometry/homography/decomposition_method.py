from enum import Enum


class HomographyDecompositionMethod(Enum):
    """
    Algebraic route from a calibrated homography to its rotations, translations, and normals.

    Both split ``H = R + t n^T``, scaled so that its middle singular value is 1,
    into the same four solutions; they differ in conditioning and assumptions.

    Attributes
    ----------
    FAUGERAS : HomographyDecompositionMethod
        Faugeras and Lustman (1988): the singular value decomposition of the
        homography itself, in which the normal, rotation, and translation have
        closed forms in the singular values. Backward stable, since the
        decomposition never squares the homography, and the four solutions come
        from the signs of two square roots, so no sign is read off a quantity that
        rounding may flip. It stays exact where two singular values meet, as for
        a translation along the normal, and handles the plane separating the
        cameras. The default: the most accurate.
    MALIS_VARGAS : HomographyDecompositionMethod
        Malis and Vargas (2007), the analytic method of COLMAP and OpenCV: the
        normals from the minors of ``S = H^T H - I``, the translations and
        rotations from them. It needs only the singular values, which makes it
        about a quarter cheaper, but forming ``H^T H`` squares the conditioning:
        a near-pure rotation keeps only about half the digits of the translation
        and the normal, and a translation along the normal, where every minor
        vanishes and their signs are guessed, loses several more. It assumes
        both cameras lie on the same side of the plane (``det H > 0``) and gives
        no solution otherwise. Meant to reproduce those libraries.
    """

    FAUGERAS = "faugeras"
    MALIS_VARGAS = "malis_vargas"
