"""Tilt of a page from its Hough line directions: the estimator of v4.1, kept as a second opinion for the feature dumps."""
import numpy as np


def axis_angle(degs: np.ndarray) -> float:
    """Dominant orientation of line directions modulo 90 degrees, in [-45, 45).

    Axial mean on the 90-degree circle (angles multiplied by 4), then a median over the lines within 10 degrees of it, so the +-45 wrap is harmless.
    Lines are NOT weighted by length: long edges (page border, desk, shadows) are not text lines, and length weighting cost 10-25 points of
    <=1 degree rate on photos.
    """
    if degs.size == 0:
        return 0.0
    a = np.radians(4.0 * degs)
    mean = float(np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) / 4.0)
    dev = (degs - mean + 45.0) % 90.0 - 45.0
    near = np.abs(dev) <= 10.0
    if near.any():
        mean += float(np.median(dev[near]))
    return float((mean + 45.0) % 90.0 - 45.0)
