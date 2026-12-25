"""Out-of-sample orientation audit of 'upright' pools.

Scores every page with models that never trained on it (PP-LCNet + our v1 classifier, which saw only
Tobacco + synthetic pages) and records the posterior over clockwise classes. Pages whose posterior says
'not upright' are label-noise candidates (sideways / upside-down source scans).

    python -m src.label_audit [--drop] audit.json 'data/cache/<pool>/*.png' ...

With --drop (for new pages) our classifier is v4, and a page with a posterior below 0.5 for upright is moved to <pool>_dropped
(never deleted). In DocLayNet these were blank pages, pictures without text and upright pages with sideways figures.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from docangle import DocumentOrientationPipeline, PipelineConfig
from docangle.orientation import OrientationClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cv2.setNumThreads(2)


def main(pools, out, drop=False):
    pipe = DocumentOrientationPipeline(PipelineConfig(orient_weight=0))
    own = OrientationClassifier(os.path.join(ROOT, "models", "orient_cls_v4.onnx" if drop else "orient_cls_v1.onnx"), 2)
    res, moved = {}, 0
    for pool in pools:
        files = sorted(glob.glob(os.path.join(ROOT, pool)))
        for i, f in enumerate(files):
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            lp = pipe._lcnet_logpost(g) + own.log_posterior(g)
            p = np.exp(lp - lp.max()); p /= p.sum()
            res[os.path.relpath(f, ROOT)] = [round(float(x), 4) for x in p]
            if drop and p[0] < 0.5:
                d = os.path.dirname(f) + "_dropped"
                os.makedirs(d, exist_ok=True)
                os.replace(f, os.path.join(d, os.path.basename(f)))
                moved += 1
            if i % 500 == 0:
                print(pool, i, len(files), flush=True)
    json.dump(res, open(out, "w"))
    arr = np.array(list(res.values()))
    print("pages", len(arr), "P(upright)<0.5:", int((arr[:, 0] < 0.5).sum()), "<0.9:", int((arr[:, 0] < 0.9).sum()), "moved:", moved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pools", nargs="+", help="glob patterns relative to the repository root")
    ap.add_argument("--drop", action="store_true", help="move pages with P(upright) < 0.5 to <pool>_dropped")
    a = ap.parse_args()
    main(a.pools, a.out, a.drop)
