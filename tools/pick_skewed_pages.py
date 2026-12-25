"""Copy the benchmark source pages whose own skew must be labelled by hand (input of bench/source_skew.json).

  python -m tools.pick_skewed_pages --out data/cache/skew_label
  python tools/label_server.py data/cache/skew_label --out data/cache/skew_labels.jsonl

A page is picked when its Fourier tilt is above 1 degree, or when the tilt read from the page and from a copy turned by 17 degrees differ by
more than 0.3 degrees. The reading only selects pages; the label is the person's. The private pool `az` is not touched.
profile.json receives, for every page of the benchmark, a second reading that shares nothing with docangle (`profile_tilt`).
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from bench import datasets
from docangle import rotate_image_expanded
from docangle.fftskew import FFTSkew

POOLS = ("invoices", "tobacco_cert", "rvl_heldout", "ext_funsd", "ext_cord", "ext_doclaynet")


def profile_tilt(gray):
    """Tilt at which the row profile of letter-sized ink blobs is sharpest, within 10 degrees; photo edges and long rules do not count."""
    s = 1000 / max(gray.shape)
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    ink = (cv2.medianBlur(g, 51).astype(int) - g > 25).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, bw, bh, area = st.T
    letter = (bw < .15 * w) & (bh < .06 * h) & (bh >= 4) & (area >= 8) & (x > .02 * w) & (x + bw < .98 * w) & (y > .02 * h) & (y + bh < .98 * h)
    letter[0] = False
    ys, xs = np.nonzero(letter[lab])
    if len(ys) < 300:
        return None

    def sharpness(a):
        t = np.deg2rad(a)
        rows = ys * np.cos(t) + xs * np.sin(t)
        return (np.diff(np.bincount(np.round(rows - rows.min()).astype(int)).astype(float)) ** 2).sum()
    a = max(np.arange(-10, 10.01, .25), key=sharpness)
    return round(float(max(np.arange(a - .3, a + .31, .05), key=sharpness)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    fft, profile = FFTSkew(), {}

    def tilts(path):
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        p = profile_tilt(g)
        s = min(1.0, 1000 / max(g.shape))
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return fft.tilt(g), fft.tilt(rotate_image_expanded(g, 17)) - 17, p

    for pool in POOLS:
        files = sorted({f for seed in range(3) for f in datasets.pick(datasets.pool(pool), 100, seed)[0]})      # the pages bench.run uses
        with ThreadPoolExecutor(4) as ex:
            read = list(ex.map(tilts, files))
        picked = [f for f, (a, b, _) in zip(files, read) if abs(a) > 1 or abs((a - b + 45) % 90 - 45) > 0.3]
        profile.update({f"{pool}/{os.path.basename(f)}": p for f, (_, _, p) in zip(files, read)})
        for f in picked:
            shutil.copyfile(f, os.path.join(out, f"{pool}__{os.path.basename(f)}"))
        print(f"{pool}: {len(picked)} of {len(files)} pages to label", flush=True)
    with open(os.path.join(out, "profile.json"), "w") as f:
        json.dump(profile, f, indent=0)


if __name__ == "__main__":
    main()
