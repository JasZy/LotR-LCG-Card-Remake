"""mark_fade.py - soft transitions where a hand-marked template area meets the art along a straight edge.

The marks are often drawn as rectangles (a margin, a strip beside a disc). Applied as they are, their
straight edge against the art is a hard line. soften(alpha, mark) fades the template out towards
such edges over REACH px, outward into the art: the marked area itself always stays full template
(the marks are what the user wants as frame). Traced outlines (vines, ornaments) have no long
straight runs and keep their sharp edge.
"""
import cv2
import numpy as np

REACH = 50      # px over which the template fades out towards a straight edge
RUN = 41        # px: a straight run at least this long counts as a drawn edge


def soften(alpha, mark, reach=REACH):
    """alpha: float 0..1 or uint8 0..255 (H x W); mark: the marked template area (H x W, bool or 0..255)."""
    scale = 255.0 if alpha.dtype == np.uint8 else 1.0
    a = alpha.astype(np.float32) / scale
    m = (mark > 0).astype(np.uint8) if mark.dtype != bool else mark.astype(np.uint8)
    if not m.any():
        return alpha
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    straight = (cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((1, RUN), np.uint8)) |
                cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((RUN, 1), np.uint8)))
    # only edges with art just outside them (not where the mark meets frame or the card's border)
    art_out = cv2.dilate(((a < 0.5) & (m == 0)).astype(np.uint8), np.ones((7, 7), np.uint8))
    src = (straight & art_out).astype(np.uint8)
    if not src.any():
        return alpha
    dist = cv2.distanceTransform(1 - src, cv2.DIST_L2, 5)
    ramp = np.clip(dist / reach, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    out = np.where(m == 0, np.maximum(a, 1 - ramp), a)
    return (out * scale).astype(alpha.dtype)
