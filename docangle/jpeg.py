"""JPEG header parsing and reduced-size decoding, shared by the image and the PDF reader."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2

_SOF = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
REDUCED_GRAY = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}


def jpeg_sof(buf) -> Optional[Tuple[int, int, int, int, int]]:
    """(width, height, components, precision, SOF marker) from a JPEG header held in memory, or None."""
    mv = memoryview(buf).cast("B")
    n = len(mv)
    if n < 4 or mv[0] != 0xFF or mv[1] != 0xD8:
        return None
    i = 2
    while i + 4 <= n:
        if mv[i] != 0xFF:
            i += 1
            continue
        m = mv[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xDA:                          # start of scan before any frame header
            return None
        length = (mv[i + 2] << 8) | mv[i + 3]
        if m in _SOF:
            if i + 10 > n:
                return None
            return ((mv[i + 7] << 8) | mv[i + 8], (mv[i + 5] << 8) | mv[i + 6], mv[i + 9], mv[i + 4], m)
        i += 2 + length
    return None


def jpeg_size(path) -> Optional[Tuple[int, int]]:
    """(width, height) from the header of a JPEG file without decoding it, or None."""
    try:
        with open(path, "rb") as f:
            sof = jpeg_sof(f.read(1 << 20))      # a header behind more than 1 MB of metadata only costs the shortcut
    except OSError:
        return None
    return sof[:2] if sof else None


def reduction_factor(w: int, h: int, long_side: int) -> int:
    """Largest DCT scale 1/2/4/8 whose result is still at least ``long_side`` px on its long side (never upsamples relative to a render)."""
    f = 1
    while f < 8 and max(w, h) // (f * 2) >= long_side:
        f *= 2
    return f
