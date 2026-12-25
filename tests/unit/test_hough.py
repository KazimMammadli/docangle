"""Line directions of the pipeline's Hough pass, and the tilt the feature dumps read from them."""
import cv2
import numpy as np
import pytest

from docangle import rotate_image_expanded

from .helpers import ruled_page

pytest.importorskip("bench.hough")
from bench.hough import axis_angle  # noqa: E402


@pytest.mark.parametrize("tilt", [-40.0, -20.3, -5.0, 0.7, 13.3, 30.0, 44.0])
def test_hough_slope_recovers_tilt_incl_near_boundary(pipe, tilt):
    gray = cv2.cvtColor(ruled_page(), cv2.COLOR_BGR2GRAY)
    rot = rotate_image_expanded(gray, tilt)
    degs = pipe._hough_lines(rot)
    slope, n = axis_angle(degs), degs.size
    expected = -((tilt + 45.0) % 90.0 - 45.0)  # image y axis points down: CCW page tilt = negative slope
    assert n > 20
    diff = abs((slope - expected + 45.0) % 90.0 - 45.0)  # compare mod 90 (boundary wraps legitimately)
    # HoughLinesP uses 1-degree theta bins, so perfectly straight synthetic lines quantise to <=0.5 deg.
    assert diff < 0.75, (slope, expected)


def test_line_count_stops_when_one_part_of_the_page_has_enough(pipe):
    page = cv2.cvtColor(ruled_page(), cv2.COLOR_BGR2GRAY)
    assert 8 <= pipe._hough_lines(page, 8).size < pipe._hough_lines(page).size
    sparse = np.full((1000, 800), 255, np.uint8)
    for y in range(80, 1000, 160):                       # one rule in each sixth: no part has enough, the page has
        cv2.line(sparse, (100, y), (700, y), 0, 3)
    whole = pipe._hough_lines(sparse).size
    assert whole >= 8 and pipe._hough_lines(sparse, 8).size == whole
    assert pipe._hough_lines(np.full((1000, 800), 255, np.uint8), 8).size == 0


def _axis_err(a, b):
    return abs((a - b + 45.0) % 90.0 - 45.0)


@pytest.mark.parametrize("true", [0.0, 3.2, -17.0, 30.0, 44.0, 45.0, -44.5])
def test_axis_angle_circular_handles_the_pm45_wrap(true):
    rng = np.random.default_rng(1)
    dirs = true + 90.0 * rng.integers(0, 4, 60) + rng.normal(0, 0.8, 60)   # lines along both page axes
    assert _axis_err(axis_angle(dirs), true) < 0.6


def test_axis_angle_ignores_stray_lines():
    dirs = np.concatenate([np.full(40, 7.0), np.array([30.0, -20.0, 55.0])])
    assert _axis_err(axis_angle(dirs), 7.0) < 0.5
