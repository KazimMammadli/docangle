"""Inputs that used to be read only in part, or misread, without a word."""
import json

import cv2
import numpy as np
import pytest

from docangle import ImageReadError, rotate_image_expanded
from docangle.__main__ import main
from docangle.pipeline import _READ_RASTER, _read, _read_gray, _to_gray, upright

from .helpers import ruled_page


@pytest.fixture
def tiff(tmp_path):
    p = tmp_path / "scan.tif"
    pages = [ruled_page(), rotate_image_expanded(ruled_page(seed=1), 7), rotate_image_expanded(ruled_page(seed=2), -5)]
    assert cv2.imwritemulti(str(p), pages)
    return p, pages


def test_every_page_of_a_tiff_can_be_read(pipe, tiff):
    path, pages = tiff
    assert [r.angle for r in pipe.predict_pdf(path, consensus=False)] == [pipe.predict(p).angle for p in pages]
    img, res = pipe.correct(path, page=1)
    assert res.angle == pipe.predict(pages[1]).angle and np.array_equal(img, upright(pages[1], res.angle))
    with pytest.raises(ImageReadError):
        pipe.predict(path, page=3)


def test_cli_says_when_it_reads_only_one_page_and_reads_all_on_request(tiff, tmp_path, capsys):
    path, _ = tiff
    assert main([str(path), "--json"]) == 0
    out = capsys.readouterr()
    assert len(out.out.splitlines()) == 1 and "3 pages" in out.err and "--page all" in out.err
    assert main([str(path), "--json", "--page", "all", "-o", str(tmp_path / "out")]) == 0
    out = capsys.readouterr()
    assert [json.loads(x)["file"] for x in out.out.splitlines()] == [f"{path}#{k}" for k in (1, 2, 3)] and not out.err
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["scan_p1.png", "scan_p2.png", "scan_p3.png"]


def test_cli_names_the_files_of_a_folder_it_skips(tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "a.png"), ruled_page())
    (tmp_path / "IMG_1.HEIC").write_bytes(b"x")
    assert main([str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert "IMG_1.HEIC" in err and "JPEG" in err


@pytest.mark.parametrize("bits", [10, 12, 16])
def test_high_bit_depth_uses_the_real_range(tmp_path, bits):
    gray = _to_gray(ruled_page())
    deep = (gray.astype(np.uint16) << (bits - 8)) | (gray >> (16 - bits))
    assert np.array_equal(_to_gray(deep), gray)
    cv2.imwrite(str(tmp_path / "deep.png"), deep)
    assert np.array_equal(_read_gray(tmp_path / "deep.png", 1000), gray)
    assert upright(deep, 10).max() == deep.max()          # the filled corners are as white as the paper


def test_a_float_image_may_overshoot_one():
    page = ruled_page().astype(np.float32) / 255
    page[0, 0] = 1.001
    assert np.abs(_to_gray(page).astype(int) - _to_gray(ruled_page())).max() <= 1


def test_transparent_paper_is_white(tmp_path):
    ink = 255 - _to_gray(ruled_page())
    rgba = np.dstack([np.zeros((*ink.shape, 3), np.uint8), ink])           # black strokes on nothing
    assert np.array_equal(_to_gray(rgba), 255 - ink)
    path = tmp_path / "t.png"
    cv2.imwrite(str(path), rgba)
    assert np.array_equal(_read_gray(path, 1000), 255 - ink)
    assert np.array_equal(_read(path, _READ_RASTER)[:, :, 0], 255 - ink)


def test_an_opaque_or_unused_alpha_channel_changes_nothing(tmp_path):
    page = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    for a in (0, 255):
        assert np.array_equal(_to_gray(np.dstack([page, np.full(page.shape[:2], a, np.uint8)])), _to_gray(page))
    path = str(tmp_path / "o.png")
    cv2.imwrite(path, np.dstack([page, np.full(page.shape[:2], 255, np.uint8)]))
    assert np.array_equal(_read_gray(path, 1000), cv2.imread(path, cv2.IMREAD_GRAYSCALE))


def test_ordinary_files_are_read_as_before(tmp_path):
    page = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    for ext in ("png", "jpg", "bmp", "tif", "webp"):
        path = str(tmp_path / f"p.{ext}")
        cv2.imwrite(path, page)
        assert np.array_equal(_read_gray(path, 1000), cv2.imread(path, cv2.IMREAD_GRAYSCALE)), ext
        assert np.array_equal(_read(path, _READ_RASTER), cv2.imread(path, _READ_RASTER)), ext
