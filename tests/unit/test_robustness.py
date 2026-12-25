"""Inputs and process models that used to hang, abort a batch, grow without bound or overwrite the original."""
import multiprocessing as mp
import os
import shutil
import struct
import zlib

import cv2
import numpy as np
import pytest

from docangle.__main__ import main
from docangle.fftskew import FFTSkew

from .helpers import ruled_page


def _angle(pipe, page, q):
    q.put(pipe.predict(page).angle)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*multi-threaded, use of fork:DeprecationWarning")
def test_predict_works_in_a_forked_child_after_the_parent_has_predicted(pipe):
    page = ruled_page()
    expected = pipe.predict(page).angle
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    child = ctx.Process(target=_angle, args=(pipe, page, q))
    child.start()
    try:
        assert q.get(timeout=20) == expected
        child.join(20)
        assert child.exitcode == 0
    finally:
        child.kill()


def _huge_png():
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 40000, 40000, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b""))


def test_an_oversized_file_and_extreme_shapes_do_not_abort_a_batch(pipe, tmp_path):
    big = tmp_path / "big.png"
    big.write_bytes(_huge_png())
    strip = np.tile(np.arange(64, dtype=np.uint8), (70000, 1))
    res = pipe.predict_batch([ruled_page(), str(big), strip, np.zeros((0, 0, 3), np.uint8)])
    assert res[0].angle is not None
    assert [r.reasons for r in res[1:]] == [["UNREADABLE"], ["IMAGE_TOO_SMALL"], ["UNREADABLE"]]
    assert all(r.needs_review for r in res[1:])


def test_window_memory_does_not_grow_with_the_number_of_page_shapes():
    import tracemalloc
    fft, rng = FFTSkew(), np.random.default_rng(0)
    page = rng.integers(0, 255, (512, 512), np.uint8)
    fft.tilt(page)
    tracemalloc.start()
    for w in range(200, 260):
        fft.tilt(page[:, :w])
    grown = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert grown < 1_000_000


@pytest.mark.parametrize("folder", [False, True])
def test_cli_refuses_to_overwrite_its_input(tmp_path, capsys, folder):
    src = tmp_path / "page.png"
    cv2.imwrite(str(src), ruled_page())
    before = src.read_bytes()
    target = tmp_path if folder else src
    assert main([str(target), "-o", str(target)]) == 2
    assert "overwrite" in capsys.readouterr().err
    assert src.read_bytes() == before


def test_cli_still_writes_next_to_the_input(tmp_path):
    src = tmp_path / "page.png"
    cv2.imwrite(str(src), ruled_page())
    shutil.copy(src, tmp_path / "old.png")
    assert main([str(src), "-o", str(tmp_path / "old.png")]) == 0       # another existing file may be replaced, as before
