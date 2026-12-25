"""Hybrid document orientation pipeline (Fourier tilt mod 90 -> classifiers -> fallback).

Angle convention: CCW-positive degrees in [-180, 180]. A page rotated CCW by
``a`` degrees yields ``angle == a``; ``correct`` rotates by ``-a`` to restore it.

Stages
------
1. Fine tilt mod 90 in [-45, 45]: Fourier radial projection; Hough only counts the text lines.
2. PP-LCNet + own classifier: which of 0/90/180/270 the axis-aligned page is in.
3. Fallback: global regressor when the classifiers are unsure and the tilt is near +-45.
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from . import _models
from .errors import ImageReadError, ModelNotFoundError, UndeterminedOrientation
from .docrop import find_document
from .fftskew import FFTSkew
from .jpeg import REDUCED_GRAY, jpeg_size, reduction_factor
from .orientation import OrientationClassifier
from .regressor import AngleRegressor, make_session

ImageLike = Union[str, "os.PathLike[str]", np.ndarray]

_LCNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_LCNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# (gray / 255 - mean) / std for every gray level and channel: same float32 arithmetic as the direct formula (bit-identical
# result), but one table lookup per pixel instead of five passes over a 4x3x224x224 float array.
_LCNET_LUT = np.stack([(np.arange(256, dtype=np.float32) / 255.0 - m) / s for m, s in zip(_LCNET_MEAN, _LCNET_STD)])
_LCNET_CW_LABELS = (0, 90, 180, 270)  # model classes are clockwise degrees


# --------------------------------------------------------------------------- #
# Config / result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PipelineConfig:
    """All tunable constants in one hashable place (store it with benchmark results)."""

    working_max_dim: int = 1000
    fft_size: int = 512                      # canvas of the Fourier estimate
    # Fallback rules
    boundary_slope_threshold: float = 25.0   # |tilt| above this -> near the +-45 ambiguity
    lcnet_score_threshold: float = 0.88      # ... and fused score below this -> ask the regressor
    lcnet_hard_floor: float = 0.60           # fused score (both classifiers) below this always asks the regressor
    disagree_threshold: float = 45.0         # regressor overrides only if it differs by more
    override_axis_gap: float = 5.0           # ... and only if its tilt (modulo 90) is at least this far from the Fourier tilt: a different axis means the
                                             # Fourier tilt followed the background; on the same axis the classifiers are right far more often (0 = v4.5)
    min_lines: int = 8                       # fewer Hough lines -> text-less page path
    # Hough / edge settings
    margin_fraction: float = 0.025           # ignore edges this close to the border
    # Input gates
    min_side: int = 64
    min_std: float = 2.0                     # grey-level std below this = blank page
    # Confidence -> review policy
    fallback_penalty: float = 0.30           # subtracted when the regressor overrode the classifiers
    high_confidence: float = 0.97
    review_confidence: float = 0.95          # below this -> needs_review
    # Coarse classifier
    lcnet_weight: float = 1.0                # weight of PP-LCNet log-posterior in the coarse vote
    orient_weight: float = 1.0               # weight of our own classifier; 0 = run without it (otherwise a missing model is an error)
    orient_temperature: float = 1.0          # calibration temperature of our classifier
    orient_onnx_path: Optional[str] = None
    use_regressor_fallback: bool = True
    ambiguity_flag: bool = False             # model-free: when the fallback TRIGGER fires (low posterior, or tilt near +-45 and posterior < 0.88) but the
                                             # regressor is off, only flag the page (fallback_triggered, penalty, reason AMBIGUOUS_QUADRANT)
    lcnet_rots: Tuple[int, ...] = (0, 1, 2, 3)   # which 90-degree rotations PP-LCNet votes over
    lcnet_crops: Tuple[str, ...] = ("center",)   # "center" (PP-LCNet standard crop) and/or "full" (whole page squashed)
    orient_rots: Tuple[int, ...] = (0, 2)        # rotations our classifier votes over (0 and 180 decide flips)
    early_exit_score: float = 0.95           # a first vote over every second PP-LCNet rotation and one of our classifier decides alone when its score
                                             # reaches this (about 19 of 20 pages); otherwise all rotations above vote. > 1 = always all of them
    close_up_weight: float = 1.0             # in that second vote both classifiers also read four overlapping parts (60 % x 60 %) of the page, whose text is
                                             # larger in their small input; weight of the parts' mean log-posterior, 0 = off
    pdf_long_side: int = 1400                # PDF pages are rendered to this long side (px) before analysis
    reduced_jpeg_decode: bool = True         # decode big JPEG files at 1/2..1/8 scale (analysis uses <= working_max_dim px)
    pdf_fast_path: bool = False              # predict(): take a scanned page's single JPEG directly instead of rendering it (docangle/pdf_fast.py,
                                             # opt-in; DOCANGLE_PDF_FAST=0 disables it; unusual pages always fall back to rendering)
    doc_crop: bool = True                    # photos that show the page small on a desk: find the document first and analyse only that part (docangle/docrop.py,
                                             # model-free, ~3 ms; the angle is the angle of the whole image). If the answer on that part is unsure and the one on the whole image is not, the latter counts
    doc_crop_max_area: float = 0.25          # the document region counts only if it covers less than this share of the image (a page that fills the frame is left alone;
                                             # 0.25 = tuned on SmartDoc, where pages cover a median 11.7 % of the frame, 5th-95th percentile 7.2-16.2 %; 0.6 also touches normal pages)
    # Runtime
    ort_provider: str = "cpu"                # "cpu" (default) or "cuda": run the three ONNX models on the GPU (needs onnxruntime-gpu; the Fourier / Hough / resize
                                             # parts stay on the CPU). Experimental, see reports/FINAL_REPORT.md
    ort_spinning: bool = True                # False: idle ONNX Runtime threads sleep instead of busy-waiting (identical results; together with OpenCV on one
                                             # thread 29-35 % less CPU in batches, reports/cpu_knobs.txt; the CLI uses both for batches)
    ort_intra_threads: int = 2               # ONNX Runtime threads of PP-LCNet and of the regressor
    orient_intra_threads: int = 0            # threads of our classifier (the longest branch); 0 = same as ort_intra_threads
    onnx_path: Optional[str] = None
    lcnet_onnx_path: Optional[str] = None

    def __post_init__(self):
        if self.working_max_dim < 256:
            raise ValueError("working_max_dim must be >= 256")
        if not 0.0 <= self.review_confidence <= self.high_confidence <= 1.0:
            raise ValueError("need 0 <= review_confidence <= high_confidence <= 1")
        if self.ort_provider not in ("cpu", "cuda"):
            raise ValueError("ort_provider must be 'cpu' or 'cuda'")
        if self.lcnet_weight <= 0 and self.orient_weight <= 0:
            raise ValueError("at least one of lcnet_weight and orient_weight must be positive")
        if not (self.lcnet_rots and self.lcnet_crops and self.orient_rots):
            raise ValueError("lcnet_rots, lcnet_crops and orient_rots must not be empty")


@dataclass
class Result:
    """Outcome for one page. ``angle`` is None only when ``reason`` explains why."""

    angle: Optional[float]
    confidence: float
    quality: str                  # HIGH_CONFIDENCE | MEDIUM_CONFIDENCE | NEEDS_HUMAN_REVIEW | UNDETERMINED
    needs_review: bool
    reasons: List[str] = field(default_factory=list)
    num_lines: int = 0            # straight segments found; often of one part of the page only: the search stops once there are enough for a page with text
    lcnet_score: Optional[float] = None
    fine_tilt: Optional[float] = None       # Fourier tilt used to straighten the page, degrees
    fallback_triggered: bool = False
    posterior: Optional[List[float]] = None  # fused posterior over the 4 clockwise classes (0, 90, 180, 270) of the straightened page
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_angle(angle: float) -> float:
    """Wrap to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def angular_distance(a: float, b: float) -> float:
    """Shortest circular distance in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def rotate_image_expanded(img: np.ndarray, angle_deg: float, border_val=255, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Rotate CCW by ``angle_deg`` on a canvas large enough to keep every corner (bilinear by default: the analysis path)."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    bound_w = int(math.ceil(h * abs(M[0, 1]) + w * abs(M[0, 0])))
    bound_h = int(math.ceil(h * abs(M[0, 0]) + w * abs(M[0, 1])))
    M[0, 2] += bound_w / 2.0 - center[0]
    M[1, 2] += bound_h / 2.0 - center[1]
    if img.ndim == 2 or img.shape[2] == 1:
        bv = border_val[0] if isinstance(border_val, (tuple, list)) else border_val
    else:
        bv = border_val if isinstance(border_val, (tuple, list)) else (border_val,) * img.shape[2]
    return cv2.warpAffine(img, M, (bound_w, bound_h), flags=interpolation, borderValue=bv)


def _white_level(arr: np.ndarray) -> float:
    """Value of white: 10- and 12-bit data often come in uint16 arrays, and a resampled 0..1 float image overshoots 1 a little."""
    if arr.dtype == np.uint16:
        return (1 << max(8, int(arr.max()).bit_length())) - 1 if arr.size else 65535
    if np.issubdtype(arr.dtype, np.floating):
        return 1.0 if not arr.size or float(np.nanmax(arr)) <= 2.0 else 255.0
    return 255


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr >> (_white_level(arr).bit_length() - 8)).astype(np.uint8)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if np.issubdtype(arr.dtype, np.floating):
        a = np.nan_to_num(arr.astype(np.float32))
        return np.clip(a * 255.0 if _white_level(a) == 1.0 else a, 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.uint8)
    raise ImageReadError(f"unsupported dtype: {arr.dtype}")


def _on_white(bgra: np.ndarray) -> np.ndarray:
    """BGR of an 8-bit BGRA image: transparent parts show white paper (an alpha channel that is 0 everywhere is unused, not transparent)."""
    alpha = bgra[:, :, 3:]
    if alpha.min() == 255 or alpha.max() == 0:
        return bgra[:, :, :3]
    a = alpha.astype(np.float32) / 255.0
    return np.rint(bgra[:, :, :3] * a + 255.0 * (1.0 - a)).astype(np.uint8)


def _to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        raise ImageReadError(f"empty image: shape {arr.shape}")
    a = _to_uint8(arr)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        c = a.shape[2]
        if c == 1:
            return a[:, :, 0]
        if c == 3:
            return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        if c == 4:
            return cv2.cvtColor(_on_white(a), cv2.COLOR_BGR2GRAY)
    raise ImageReadError(f"unsupported image shape: {arr.shape}")


def upright(img: np.ndarray, angle: float, expand: bool = True, interpolation: int = cv2.INTER_CUBIC,
            lossless_quarter_turns: bool = True, min_tilt: float = 0.1) -> np.ndarray:
    """Rotate ``img`` by ``-angle`` (white border). Works on uint8/uint16/float, gray or colour.

    This is the image that goes on to an OCR, so it is resampled as little as possible (reports/FINAL_REPORT.md section 20):
      * the part of the correction that is a multiple of 90 degrees is done losslessly (``np.rot90``: same pixels, no resampling);
      * a remaining tilt below ``min_tilt`` degrees (0.1 = the resolution of the angle estimate) is left alone: any resampling blurs the page, and a
        correction smaller than the estimate's own error cannot make it better (the estimate of a flat page is often +-0.01 degrees);
      * a larger remaining tilt (at most 45 degrees) is resampled once, bicubic (one pass keeps about three quarters of the edge sharpness of a
        page, bilinear about half).
    ``lossless_quarter_turns=False, interpolation=cv2.INTER_LINEAR`` reproduces the behaviour of versions before 4.3.2.
    """
    white = _white_level(img)
    if expand and lossless_quarter_turns:
        a = -float(angle)                                  # counter-clockwise rotation to apply
        k = int(round(a / 90.0))
        rest = a - 90.0 * k                                # in [-45, 45]
        out = np.ascontiguousarray(np.rot90(img, k % 4)) if k % 4 else img
        if abs(rest) < max(float(min_tilt), 0.005):        # exact quarter turn, or a tilt too small to correct: no resampling
            return out if k % 4 else np.array(img, copy=True)
        res = rotate_image_expanded(out, rest, border_val=white, interpolation=interpolation)
        if res.dtype != np.uint8:                          # bicubic can overshoot the range of float and 10/12-bit data; 8-bit saturates by itself
            res = np.clip(res, min(img.min().item(), white), max(img.max().item(), white))
        return res
    if expand:
        return rotate_image_expanded(img, -angle, border_val=white, interpolation=interpolation)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle, 1.0)
    bv = (white,) * img.shape[2] if img.ndim == 3 else white
    return cv2.warpAffine(img, M, (w, h), flags=interpolation, borderValue=bv)


def _is_pdf(path) -> bool:
    return os.fspath(path).lower().endswith(".pdf")


def _read_gray(path, target_long_side: int, page: int = 0) -> np.ndarray:
    """Grayscale read; large JPEGs are decoded at 1/2, 1/4 or 1/8 scale (JPEG DCT scaling) as long as the result is
    still >= ``target_long_side`` px, which is all the analysis uses. Saves ~10 ms on a 12 MP phone photo."""
    size = jpeg_size(path)
    f = reduction_factor(*size, target_long_side) if size else 1
    if f > 1:
        return _read(path, REDUCED_GRAY[f])
    return _to_gray(_read(path, _READ_GRAY, page))


def _has_png_alpha(path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(26)
    except OSError:
        return False
    return head.startswith(b"\x89PNG") and head[25:] in (b"\x04", b"\x06")


def _read(path, flags, page: int = 0) -> np.ndarray:
    name = os.fspath(path)
    try:
        if page:                        # a page of a multi-page TIFF
            pages = cv2.imreadmulti(name, start=page, count=1, flags=flags)[1]
            img = pages[0] if pages else None
        else:
            img = cv2.imread(name, flags)
            if img is not None and _has_png_alpha(path):        # the flags drop the alpha channel: transparent paper would turn black
                rgba = cv2.imread(name, cv2.IMREAD_UNCHANGED)
                if rgba.dtype == np.uint8 and rgba.ndim == 3 and rgba.shape[2] == 4 and rgba[:, :, 3].min() < 255:
                    img = _on_white(rgba)
    except cv2.error as e:              # e.g. more pixels than OpenCV accepts
        raise ImageReadError(f"could not read image: {path}: {e}") from e
    if img is None:
        raise ImageReadError(f"could not read image: {path}" + (f", page {page}" if page else ""))
    return img


def page_count(path) -> int:
    """Pages of a PDF or a multi-page TIFF; 1 for any other image (also an unreadable one)."""
    if _is_pdf(path):
        from .pdf import pdf_page_count
        return pdf_page_count(path)
    return max(1, cv2.imcount(os.fspath(path))) if os.fspath(path).lower().endswith((".tif", ".tiff")) else 1


# The raster that correct() / render_upright() rotate. IMREAD_UNCHANGED would ignore the EXIF orientation tag, while the grayscale
# read used for the analysis applies it: the angle would then describe a different image than the one that is rotated.
# Colour or grey as stored, 8 or 16 bit, EXIF orientation applied (transparent parts of a PNG become white).
_READ_RASTER = cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
_READ_GRAY = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class DocumentOrientationPipeline:
    """Thread-safe: sessions are created once under a lock; analysis is stateless."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        # `use_regressor_fallback=False` runs without the regressor's file. A file that IS needed and is missing is an error.
        _LIVE.add(self)
        cfg = self.config
        self._onnx_path = cfg.onnx_path or (_models.get("document_angle_detector_large.onnx") if cfg.use_regressor_fallback else None)
        self._lcnet_path = cfg.lcnet_onnx_path or _models.get("pp_lcnet_doc_ori.onnx")
        for p in ((self._onnx_path,) if cfg.use_regressor_fallback else ()) + (self._lcnet_path,):
            if not os.path.isfile(p):
                raise ModelNotFoundError(
                    f"required model file not found: {p}. Without DOCANGLE_MODELS_DIR the models come from the repository's models/ folder "
                    f"or the first-use download; with it, that folder must contain them."
                    + (" The 360-degree regressor is optional: PipelineConfig(use_regressor_fallback=False) runs without it." if p == self._onnx_path else ""))
        self._regressor = (AngleRegressor(self._onnx_path, self.config.ort_intra_threads, self.config.ort_spinning, self.config.ort_provider)
                           if cfg.use_regressor_fallback else None)
        self._lcnet = None
        self._lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._fft = FFTSkew(self.config.fft_size)
        op = self.config.orient_onnx_path or (_models.get("orient_cls_v5.onnx") if self.config.orient_weight > 0 else "")
        if self.config.orient_weight > 0 and not os.path.isfile(op):                  # never continue silently on PP-LCNet alone: it is far less accurate (docs/06 6.5)
            raise ModelNotFoundError(
                f"required model file not found: {op}. The own classifier is part of the default pipeline; see models/README.md, or set "
                f"PipelineConfig(orient_weight=0) to run without it knowingly.")
        self._orient = OrientationClassifier(op, self.config.orient_intra_threads or self.config.ort_intra_threads, self.config.ort_spinning, self.config.ort_provider) if self.config.orient_weight > 0 else None

    # ---- models ---------------------------------------------------------- #
    def _lcnet_session(self):
        if self._lcnet is None:
            with self._lock:
                if self._lcnet is None:
                    sess = make_session(self._lcnet_path, self.config.ort_intra_threads, self.config.ort_spinning, self.config.ort_provider)
                    shp = sess.get_outputs()[0].shape
                    if len(shp) != 2 or shp[1] != 4:
                        raise ModelNotFoundError(f"unexpected PP-LCNet output shape {shp}; expected [N, 4]")
                    self._lcnet = sess
        return self._lcnet

    def _lcnet_view_set(self, gray: np.ndarray, rots: Sequence[int] = (0, 1, 2, 3)) -> Tuple[List[np.ndarray], List[int]]:
        """224x224 uint8 views for every rotation in ``rots`` x configured crop, and the rotation each one shows.

        The page is resized once per crop and the small image is rotated (resizing commutes with 90-degree rotation
        up to one gray level on ~1.5 % of the pixels), instead of rotating and resizing the full-size canvas 4 times.
        """
        cfg = self.config
        center = full = None
        if "center" in cfg.lcnet_crops:      # PP-LCNet standard preprocessing: short side 256, centre crop 224
            h, w = gray.shape[:2]
            scale = 256.0 / min(h, w)
            center = cv2.resize(gray, (max(224, round(w * scale)), max(224, round(h * scale))), interpolation=cv2.INTER_LINEAR)
        if "full" in cfg.lcnet_crops:        # whole page squashed
            full = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        views, owner = [], []
        for r in rots:
            if center is not None:
                c = np.rot90(center, r)
                y0, x0 = (c.shape[0] - 224) // 2, (c.shape[1] - 224) // 2
                views.append(c[y0:y0 + 224, x0:x0 + 224])
                owner.append(r)
            if full is not None:
                views.append(np.rot90(full, r))
                owner.append(r)
        return views, owner

    @staticmethod
    def _lcnet_blob(views: List[np.ndarray]) -> np.ndarray:
        """(N, 3, 224, 224) float32 network input from N gray uint8 views."""
        g = np.stack(views)
        return np.ascontiguousarray(np.take(_LCNET_LUT, g, axis=1).transpose(1, 0, 2, 3))

    def _lcnet_logpost(self, gray: np.ndarray, rots: Sequence[int] = (0, 1, 2, 3)) -> np.ndarray:
        """Log-posterior over clockwise classes (0, 90, 180, 270) from PP-LCNet.

        The page is shown in the given 90-degree rotations and the configured crops. A page of clockwise class c
        looks like class (c - r) when rotated CCW by 90*r, so every view is a vote for c; the mean
        log-probability over views is renormalised.
        """
        sess = self._lcnet_session()
        name = sess.get_inputs()[0].name
        views, owner = self._lcnet_view_set(gray, rots)
        probs = sess.run(None, {name: self._lcnet_blob(views)})[0]
        lp = np.array([np.mean([np.log(probs[i][(c - owner[i]) % 4] + 1e-6) for i in range(len(views))]) for c in range(4)])
        return lp - (lp.max() + np.log(np.exp(lp - lp.max()).sum()))

    def _executor(self) -> ThreadPoolExecutor:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=3)
        return self._pool

    def _coarse(self, gray: np.ndarray) -> Tuple[float, float, np.ndarray]:
        """(CCW degrees in {0,90,180,270}, posterior of that class, posterior vector over CW classes)."""
        cfg = self.config
        if cfg.early_exit_score <= 1:
            first = self._vote(gray, cfg.lcnet_rots[::2], cfg.orient_rots[:1])
            if first[1] >= cfg.early_exit_score:
                return first
        return self._vote(gray, cfg.lcnet_rots, cfg.orient_rots, cfg.close_up_weight)

    @staticmethod
    def _logpost(classifier: Callable, gray: np.ndarray, rots: Sequence[int], close_up: float) -> np.ndarray:
        """Log-posterior of one classifier for the page, plus ``close_up`` times its mean over the four corner parts, each at 0 and 180 degrees."""
        lp = classifier(gray, rots)
        if close_up:
            h, w = gray.shape
            a, b = int(h * 0.6), int(w * 0.6)
            lp = lp + close_up * np.mean([classifier(gray[y:y + a, x:x + b], (0, 2)) for y in (0, h - a) for x in (0, w - b)], axis=0)
        return lp

    def _vote(self, gray: np.ndarray, lc_rots: Sequence[int], own_rots: Sequence[int], close_up: float = 0.0) -> Tuple[float, float, np.ndarray]:
        cfg = self.config
        own = None
        if self._orient is not None:
            own = self._executor().submit(self._logpost, partial(self._orient.log_posterior, temperature=cfg.orient_temperature), gray, own_rots, close_up)
        lp = cfg.lcnet_weight * self._logpost(self._lcnet_logpost, gray, lc_rots, close_up) if cfg.lcnet_weight else 0.0     # weight 0: PP-LCNet is not even run
        if own is not None:
            lp = lp + cfg.orient_weight * own.result()
        post = np.exp(lp - lp.max())
        post /= post.sum()
        idx = int(np.argmax(post))
        return float((360 - _LCNET_CW_LABELS[idx]) % 360), float(post[idx]), post

    # ---- geometry -------------------------------------------------------- #
    def _hough_lines(self, gray: np.ndarray, enough: int = 0) -> np.ndarray:
        """Directions (degrees, any sign) of the straight segments found on ``gray``: their number tells a page with text from one without.

        With ``enough``, the sixth of the page with most edges is searched first; the rest only when it has fewer segments than that.
        """
        cfg = self.config
        h, w = gray.shape[:2]
        m = max(h, w)
        if m > cfg.working_max_dim:
            s = cfg.working_max_dim / m
            gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        v = float(np.median(gray[::8, ::8]))
        edges = cv2.Canny(gray, int(max(20, min(100, 0.67 * v))), int(max(60, min(220, 1.33 * v))), apertureSize=3)

        if cfg.margin_fraction > 0:
            sh, sw = edges.shape[:2]
            my = max(4, int(sh * cfg.margin_fraction))
            mx = max(4, int(sw * cfg.margin_fraction))
            edges[:my, :] = 0
            edges[-my:, :] = 0
            edges[:, :mx] = 0
            edges[:, -mx:] = 0

        dim = max(edges.shape[:2])
        full = dim >= 1000
        for part in ([max(np.array_split(edges, 6), key=cv2.countNonZero)] if enough else []) + [edges]:
            lines = cv2.HoughLinesP(part, 1, np.pi / 180, threshold=65 if full else 60, minLineLength=max(30, int(40 * min(dim, 1000) / 1000.0)),
                                    maxLineGap=6 if full else 5)
            pts = np.empty((0, 4)) if lines is None else lines.reshape(-1, 4)           # OpenCV 4 returns (N,1,4); OpenCV 5 returns (N,4)
            degs = np.degrees(np.arctan2(pts[:, 3] - pts[:, 1], pts[:, 2] - pts[:, 0]))
            degs = degs[np.abs(np.abs(degs) - 45.0) >= 0.5]  # exact 45 = scanner aliasing artefact
            if enough and degs.size >= enough:
                break
        return degs

    # ---- core ------------------------------------------------------------ #
    def analyze(self, gray: np.ndarray) -> Result:
        """Analyse an 8-bit single-channel image."""
        t0, cfg = time.perf_counter(), self.config
        box = find_document(gray, max_area=cfg.doc_crop_max_area) if cfg.doc_crop and min(gray.shape[:2]) >= cfg.min_side else None
        if box is None or min(box[3] - box[1], box[2] - box[0]) < cfg.min_side:
            return self._analyze(gray)
        res = self._analyze(gray[box[1]:box[3], box[0]:box[2]])
        if res.needs_review:                 # the finder may have cut out one paragraph of a page that fills the image: a sure answer on the whole image wins
            whole = self._analyze(gray)
            if not whole.needs_review or res.angle is None:
                res = whole
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _analyze(self, gray: np.ndarray) -> Result:
        t0 = time.perf_counter()
        cfg = self.config
        h, w = gray.shape[:2]
        if min(h, w) < cfg.min_side or min(h, w) * cfg.working_max_dim < 8 * max(h, w):    # or a strip only a few pixels wide on the canvas
            return self._undetermined("IMAGE_TOO_SMALL", t0)
        m = max(h, w)
        work = cv2.resize(gray, (int(w * cfg.working_max_dim / m), int(h * cfg.working_max_dim / m)),
                          interpolation=cv2.INTER_AREA) if m > cfg.working_max_dim else gray
        if float(work[::2, ::2].std()) < cfg.min_std:
            return self._undetermined("NO_CONTENT", t0)

        # The Fourier tilt is on the critical path; the Hough pass only supplies the line count, so it runs next to the classifiers.
        lines = self._executor().submit(self._hough_lines, work, cfg.min_lines)
        fine_tilt = self._fft.tilt(work)
        coarse, score, post = self._coarse(rotate_image_expanded(work, -fine_tilt))
        angle = normalize_angle(fine_tilt + coarse)
        n_lines = int(lines.result().size)
        if n_lines < cfg.min_lines:          # reviewed anyway; the classifiers' angle was better here than the regressor's (reports/FINAL_REPORT.md section 15)
            return Result(angle=round(angle, 2), confidence=0.40, quality="NEEDS_HUMAN_REVIEW",
                          needs_review=True, reasons=["TOO_FEW_LINES"], num_lines=n_lines, fine_tilt=fine_tilt,
                          fallback_triggered=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        reasons: List[str] = []
        fallback = False
        if score < cfg.lcnet_hard_floor or (abs(fine_tilt) > cfg.boundary_slope_threshold and score < cfg.lcnet_score_threshold):
            if cfg.use_regressor_fallback:
                alt = normalize_angle(self._regressor.predict(work))
                fallback = bool(angular_distance(angle, alt) > cfg.disagree_threshold)
                if fallback:        # the regressor's tilt is only coarse: refine it by the line direction of the page it straightens, then compare the axes
                    degs = self._hough_lines(rotate_image_expanded(work, -alt))
                    if degs.size:
                        alt = normalize_angle(alt - float(np.median((degs + 45.0) % 90.0 - 45.0)))
                    if abs((alt - fine_tilt + 45.0) % 90.0 - 45.0) >= cfg.override_axis_gap:
                        angle = alt
                        reasons.append("REGRESSOR_OVERRIDE")
            else:
                fallback = cfg.ambiguity_flag
            if fallback and not reasons:
                reasons.append("AMBIGUOUS_QUADRANT")
        if score < cfg.lcnet_hard_floor:
            reasons.append("LOW_LCNET_SCORE")
        # The line count is NOT part of the confidence: with >= 80 lines it lifted any posterior above the review threshold (section 11 there).
        conf = round(max(0.0, min(1.0, score - (cfg.fallback_penalty if fallback else 0.0))), 3)

        needs_review = conf < cfg.review_confidence
        quality = ("HIGH_CONFIDENCE" if conf >= cfg.high_confidence
                   else "MEDIUM_CONFIDENCE" if not needs_review else "NEEDS_HUMAN_REVIEW")
        return Result(angle=round(float(angle), 2), confidence=conf, quality=quality,
                      needs_review=needs_review, reasons=reasons, num_lines=n_lines,
                      lcnet_score=round(score, 3), fine_tilt=fine_tilt, fallback_triggered=fallback,
                      posterior=[round(float(x), 5) for x in post],
                      elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    @staticmethod
    def _undetermined(reason: str, t0: float) -> Result:
        return Result(angle=None, confidence=0.0, quality="UNDETERMINED", needs_review=True,
                      reasons=[reason], elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # ---- public API ------------------------------------------------------ #
    def predict(self, image: ImageLike, page: int = 0) -> Result:
        """Full result. Raises ImageReadError for unreadable input.

        ``image`` may be a path (image file; for a multi-page TIFF or a ``.pdf`` the 0-based ``page``; PDF needs pypdfium2),
        or a numpy array.
        """
        if isinstance(image, (str, os.PathLike)):
            if _is_pdf(image):
                from .pdf_fast import load_pdf_page_gray
                gray = load_pdf_page_gray(image, page, self.config.pdf_long_side, fast=self.config.pdf_fast_path)
            else:
                gray = (_read_gray(image, self.config.working_max_dim, page) if self.config.reduced_jpeg_decode
                        else _to_gray(_read(image, _READ_GRAY, page)))
        elif isinstance(image, np.ndarray):
            gray = _to_gray(image)
        else:
            raise ImageReadError("image must be a path or a numpy array")
        return self.analyze(gray)

    def _raster(self, image: ImageLike, page: int) -> np.ndarray:
        """The pixels that ``correct`` and ``render_upright`` rotate."""
        if isinstance(image, np.ndarray):
            return image
        if not isinstance(image, (str, os.PathLike)):
            raise ImageReadError("image must be a path or a numpy array")
        if _is_pdf(image):
            from .pdf import render_pdf_page
            return render_pdf_page(image, page, self.config.pdf_long_side, color=True)
        return _read(image, _READ_RASTER, page)

    def predict_angle(self, image: ImageLike, page: int = 0) -> float:
        """Angle only. Raises UndeterminedOrientation for blank/too-small pages."""
        res = self.predict(image, page)
        if res.angle is None:
            raise UndeterminedOrientation(res.reasons[0] if res.reasons else "UNKNOWN")
        return res.angle

    def correct(self, image: ImageLike, expand: bool = True, page: int = 0) -> Tuple[Optional[np.ndarray], Result]:
        """Return ``(upright_image, result)``; image is None when the result is UNDETERMINED.

        For a ``.pdf`` path the page is rendered in colour (BGR) at ``pdf_long_side`` px and that raster is returned upright.
        """
        img = self._raster(image, page)
        res = self.analyze(_to_gray(img))
        if res.angle is None:
            return None, res
        return upright(img, res.angle, expand=expand), res

    def render_upright(self, image: ImageLike, angle: float, expand: bool = True, page: int = 0) -> np.ndarray:
        """Load ``image`` (as ``correct`` does) and rotate it by ``-angle``: for results that were adjusted afterwards (job consensus)."""
        img = self._raster(image, page)
        return upright(img, angle, expand=expand)

    def correct_image(self, image: ImageLike, expand: bool = True) -> Tuple[np.ndarray, float]:
        """Compatibility helper: ``(upright_image, angle)``; raises if undetermined."""
        out, res = self.correct(image, expand=expand)
        if out is None:
            raise UndeterminedOrientation(res.reasons[0] if res.reasons else "UNKNOWN")
        return out, res.angle

    # ---- batch ----------------------------------------------------------- #
    def predict_batch(self, images: Sequence[ImageLike], max_workers: int = 4) -> List[Result]:
        """Results in input order. Unreadable inputs become UNDETERMINED/UNREADABLE (never abort the batch)."""
        return self._map([(x,) for x in images], max_workers)

    def _map(self, calls: Sequence[Tuple[Any, ...]], max_workers: int) -> List[Result]:
        def one(args):
            try:
                return self.predict(*args)
            except ImageReadError:          # a missing model or library still raises: it is not a property of one input
                return Result(angle=None, confidence=0.0, quality="UNDETERMINED", needs_review=True, reasons=["UNREADABLE"])
        if len(calls) <= 1 or max_workers <= 1:
            return [one(x) for x in calls]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            return list(ex.map(one, calls))

    # ---- jobs (multi-page consensus, opt-in) ------------------------------ #
    def predict_job(self, items: Sequence[Any], max_workers: int = 4, consensus: bool = True, eps: float = 0.05) -> List[Result]:
        """Results for the pages of ONE scan job (same document / same pile): ``items`` are paths, arrays or ``(path, page)`` pairs (PDF, TIFF).

        With ``consensus`` the other pages' orientation is used to settle unsure pages and to flag odd ones
        (``docangle.consensus``). Do not mix unrelated pages in one job (e.g. phone photos turned differently).
        """
        from .consensus import apply_job_consensus
        res = self._map([x if isinstance(x, tuple) else (x,) for x in items], max_workers)
        return apply_job_consensus(res, self.config, eps) if consensus else res

    def predict_pdf(self, path: Union[str, "os.PathLike[str]"], consensus: bool = True, eps: float = 0.05,
                    max_workers: int = 4) -> List[Result]:
        """Every page of a PDF (needs pypdfium2) or of a multi-page TIFF as one job."""
        return self.predict_job([(path, k) for k in range(page_count(path))], max_workers, consensus, eps)


# --------------------------------------------------------------------------- #
# Module-level convenience (cache keyed by config, not first-call-wins)
# --------------------------------------------------------------------------- #
_CACHE: Dict[PipelineConfig, DocumentOrientationPipeline] = {}
_CACHE_LOCK = threading.Lock()


_LIVE: "weakref.WeakSet[DocumentOrientationPipeline]" = weakref.WeakSet()


def _reset_after_fork() -> None:
    """Threads do not survive a fork: every pipeline of the child starts again with fresh locks, thread pool and (lazy) ONNX sessions.

    The parent's sessions are leaked on purpose: destroying one would wait for its missing threads forever.
    """
    global _CACHE_LOCK
    _CACHE_LOCK = threading.Lock()
    for p in list(_LIVE):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(dict(p.__dict__)))
        p.__init__(p.config)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def get_pipeline(config: Optional[PipelineConfig] = None) -> DocumentOrientationPipeline:
    cfg = config or PipelineConfig()
    with _CACHE_LOCK:
        if cfg not in _CACHE:
            _CACHE[cfg] = DocumentOrientationPipeline(cfg)
        return _CACHE[cfg]


def predict_document(image: ImageLike, config: Optional[PipelineConfig] = None) -> Result:
    return get_pipeline(config).predict(image)


def predict_document_angle(image: ImageLike, config: Optional[PipelineConfig] = None) -> float:
    return get_pipeline(config).predict_angle(image)


def correct_document(image: ImageLike, expand: bool = True, config: Optional[PipelineConfig] = None):
    return get_pipeline(config).correct_image(image, expand=expand)
