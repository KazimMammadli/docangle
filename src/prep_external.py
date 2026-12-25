"""Turn the external page datasets under data/external into upright-candidate pools under data/cache/ext_*.

    python -m src.prep_external            # funsd (scanned forms), cord_v2 (receipt photos), doclaynet (PDF page renders)
    python -m src.prep_external training         # training pools from CORD and DocLayNet-small
    python -m src.prep_external doclaynet_large  # about 8000 training + 400 val pages of DocLayNet v1.2 (downloads 12 GB)

Each pool is gray PNG, long side <= 1000 px, fixed selection (seeded). These pages are only CANDIDATES for
"upright": run `python -m src.audit_external` afterwards and look at the flagged pages (a few are really sideways).
Brno Mobile OCR in data/external is a set of 48-px TEXT-LINE crops, not pages, and is therefore not used.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import tempfile
import zipfile

import cv2
import numpy as np
import pyarrow.parquet as pq

from .prep_rvl_invoices import dhash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")
CACHE = os.path.join(ROOT, "data", "cache")
DLN_REPO, DLN_REV, DLN_SHARDS = "docling-project/DocLayNet-v1.2", "0daf93102e2efce76c3e11a274a5e0d0969391d3", 72
EVAL_POOLS = ("ext_doclaynet", "ext_funsd", "ext_cord", "rvl_inv_heldout", "real_val", "rvl_inv_val", "cord_val", "doclaynet_val")
SMALL_EXT, SMALL_TRAIN = 300, 424          # DocLayNet-small pages of ext_doclaynet, then of doclaynet_train (the rest: doclaynet_val)


def _save(name: str, idx: int, g: np.ndarray, long_side: int = 1000, cache_prefix: str = "ext_") -> str:
    d = os.path.join(CACHE, f"{cache_prefix}{name}")
    os.makedirs(d, exist_ok=True)
    s = long_side / max(g.shape)
    if s < 1:
        g = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    path = os.path.join(d, f"{name}_{idx:04d}.png")
    cv2.imwrite(path, g)
    return path


def _from_parquet(name: str, folder: str, splits=("test", "train", "validation"), limit: int = 400) -> int:
    n = 0
    for sp in splits:
        for f in sorted(glob.glob(os.path.join(EXT, folder, "data", f"{sp}-*.parquet"))):
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                col = pf.read_row_group(rg, columns=["image"]).column(0).to_pylist()
                for r in col:
                    g = cv2.imdecode(np.frombuffer(r["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                    if g is None:
                        continue
                    _save(name, n, g)
                    n += 1
                    if n >= limit:
                        return n
    return n


def _small_doclaynet() -> tuple:
    """DocLayNet-small: the zip and its page images in the seeded order the pools are cut from."""
    z = zipfile.ZipFile(os.path.join(EXT, "doclaynet_small", "data", "dataset_small.zip"))
    names = sorted(m for m in z.namelist() if m.endswith(".png") and "/images/" in m)
    return z, [names[k] for k in np.random.default_rng(7).permutation(len(names))]


def _doclaynet(limit: int = SMALL_EXT) -> int:
    """300 pages for evaluation (ext_doclaynet); the pages NOT chosen feed the training pools (see _training_pools)."""
    z, names = _small_doclaynet()
    for i, name in enumerate(names[:limit]):
        g = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        _save("doclaynet", i, g)
    return limit


def _training_pools(n_doclaynet: int = SMALL_TRAIN, n_val: int = 100, n_val_dln: int = 80) -> dict:
    """Pools for training the orientation classifier, disjoint from every evaluation pool:
    cord_train/cord_val   - CORD v2 *train* split receipts photographed by phone (800 -> 700/100)
    doclaynet_train/_val  - DocLayNet-small pages not used by ext_doclaynet
    """
    out = {}
    files = sorted(glob.glob(os.path.join(EXT, "cord_v2", "data", "train-*.parquet")))
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    i = 0
    for f in files:                                  # stream: these files are ~450 MB each
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["image"]).column(0).to_pylist():
                g = cv2.imdecode(np.frombuffer(r["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                if g is not None:
                    _save("cord_train" if i < total - n_val else "cord_val", i, g, cache_prefix="")
                i += 1
    out["cord"] = i
    z, names = _small_doclaynet()
    names = names[SMALL_EXT:SMALL_EXT + n_doclaynet + n_val_dln]
    for j, name in enumerate(names):
        g = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        _save("doclaynet_train" if j < n_doclaynet else "doclaynet_val", j, g, cache_prefix="")
    out["doclaynet"] = len(names)
    return out


def _files(pool: str) -> list:
    files = sorted(glob.glob(os.path.join(CACHE, pool, "*.png")))
    if not files:
        raise SystemExit(f"leakage guard: pool {pool!r} is empty or missing, so nothing can be checked against it")
    return files


def leaks(train_pools, eval_pools, max_share: float = 0.25) -> list:
    """Pages of ``train_pools`` that are near-duplicates of a page of ``eval_pools``. Pools are directory names under data/cache,
    or paths. dHash 32x32 of the grey page; the limit is the share of the two pages' set bits that differ, because a count of bits
    would call any two mostly white pages alike (0.25 catches rescaled and re-encoded copies)."""
    def hashes(pool):
        pages = ((f, dhash(cv2.imread(f, cv2.IMREAD_GRAYSCALE), 32, margin=2)) for f in _files(pool))
        return [(f, h, h.bit_count()) for f, h in pages]
    seen = [(h, n) for p in eval_pools for _, h, n in hashes(p)]
    return [f for p in train_pools for f, h, n in hashes(p) if any((h ^ x).bit_count() <= max_share * (n + m) for x, m in seen)]


def check_leaks(train_pools, eval_pools):
    """Abort when a train page is also an evaluation page."""
    found = leaks(train_pools, eval_pools)
    if found:
        raise SystemExit(f"leakage guard: {len(found)} train pages are also evaluation pages, e.g. {found[:5]}")


def _is_val(doc: str) -> bool:
    """One document in ten: by name, so its pages stay together and a run with more shards splits the same way."""
    return int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 10 == 0


def _choose(pages: list, n: int, rng: np.random.Generator) -> list:
    """``n`` of ``pages`` (category, document, text share, ...): equally many per category (what a small one lacks goes to the
    others), half of them from the category's third with the least text."""
    by_cat = collections.defaultdict(list)
    for p in pages:
        by_cat[p[0]].append(p)
    out = []
    for k, rows in enumerate(sorted(by_cat.values(), key=len)):
        quota = (n - len(out)) // (len(by_cat) - k)
        rows.sort(key=lambda p: p[2])
        third = len(rows) // 3
        sparse = min(third, quota // 2)
        for part, m in ((rows[:third], sparse), (rows[third:], min(len(rows) - third, quota - sparse))):
            out += [part[i] for i in rng.choice(len(part), m, replace=False)]
    return out


def _doclaynet_large(n_shards: int, n_train: int, n_val: int):
    """DocLayNet v1.2 *train* pages -> data/cache/doclaynet_large_{train,val}, split by document, half of them sparse pages.

    The shards are sorted by category, so they are taken evenly spaced over all of them, and each is deleted after use. Pages
    without a single layout box (blank) are skipped. A document with a page in an evaluation pool is dropped whole: by name for
    DocLayNet-small (its pages may lie in shards that are not downloaded), and by the hash of any page."""
    from huggingface_hub import hf_hub_download
    for p in EVAL_POOLS:
        _files(p)                                              # fail before the download, not after it
    z, names = _small_doclaynet()

    def docs(members):          # the source PDFs of these DocLayNet-small pages
        metas = (json.loads(z.read(m.replace("/images/", "/annotations/")[:-3] + "json"))["metadata"] for m in members)
        return {os.path.splitext(md["original_filename"])[0] for md in metas}
    held_out = docs(names[:SMALL_EXT] + names[SMALL_EXT + SMALL_TRAIN:])         # ext_doclaynet and doclaynet_val
    trained = docs(names[SMALL_EXT:SMALL_EXT + SMALL_TRAIN])                     # doclaynet_train: not for the new val pool
    pools = [os.path.join(CACHE, f"doclaynet_large_{s}") for s in ("train", "val")]
    if any(glob.glob(os.path.join(d, "*.png")) for d in pools):
        raise SystemExit("the doclaynet_large pools exist already: remove them first, two runs must not mix")
    pages = []                                                 # (category, document, text share, staged file, page number)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:        # on disk: /tmp may be held in RAM
        for k in np.linspace(0, DLN_SHARDS - 1, n_shards).round().astype(int):
            shard = hf_hub_download(DLN_REPO, f"data/train-{k:05d}-of-{DLN_SHARDS:05d}.parquet", repo_type="dataset",
                                    revision=DLN_REV, local_dir=tmp)
            for batch in pq.ParquetFile(shard).iter_batches(100, columns=["image", "bboxes", "category_id", "metadata"]):
                for r in batch.to_pylist():
                    if not r["bboxes"]:
                        continue
                    md = r["metadata"]
                    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                    boxes = zip(r["bboxes"], r["category_id"])         # COCO x, y, w, h; category 7 is Picture
                    text = sum(w * h for (_, _, w, h), c in boxes if c != 7) / (md["coco_width"] * md["coco_height"])
                    pages.append((md["doc_category"], os.path.splitext(md["original_filename"])[0], text,
                                  _save("page", len(pages), g, cache_prefix=tmp + os.sep), md["page_no"]))
            os.remove(shard)
            print(f"shard {k}: {len(pages)} pages so far", flush=True)
        leaked = set(leaks([os.path.join(tmp, "page")], EVAL_POOLS))
        bad = held_out | {p[1] for p in pages if p[3] in leaked}
        print(f"leakage guard: {len(leaked)} pages match an evaluation pool; {sum(p[1] in bad for p in pages)} pages of "
              "evaluated documents dropped", flush=True)
        rng = np.random.default_rng(7)
        for d, n, val in zip(pools, (n_train, n_val), (False, True)):
            os.makedirs(d, exist_ok=True)
            usable = [p for p in pages if p[1] not in bad and _is_val(p[1]) == val and not (val and p[1] in trained)]
            for cat, doc, _, f, page in _choose(usable, n, rng):
                os.replace(f, os.path.join(d, f"{cat}__{doc}__p{page}.png"))
    check_leaks(pools, EVAL_POOLS)
    for d in pools:
        print(os.path.basename(d), dict(collections.Counter(os.path.basename(f).split("__")[0] for f in _files(d))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the external page pools under data/cache/")
    ap.add_argument("only", nargs="?", choices=("funsd", "cord", "doclaynet", "training", "doclaynet_large"),
                    help="default: all of them except doclaynet_large")
    ap.add_argument("--shards", type=int, default=24, help="doclaynet_large: how many of the 72 train shards to use (0.5 GB each)")
    ap.add_argument("--pages", type=int, default=8000, help="doclaynet_large: training pages")
    ap.add_argument("--val-pages", type=int, default=400, help="doclaynet_large: val pages")
    a = ap.parse_args(argv)
    only = a.only
    # FUNSD: 199 scanned forms (test + train); CORD v2: receipts photographed by phone (test + validation)
    if only in (None, "funsd"):
        print("funsd", _from_parquet("funsd", "funsd", splits=("test", "train"), limit=199))
    if only in (None, "cord"):
        print("cord", _from_parquet("cord", "cord_v2", splits=("test", "validation"), limit=200))
    if only in (None, "doclaynet"):
        print("doclaynet", _doclaynet(300))
    if only in (None, "training"):
        print("training pools", _training_pools())
    if only == "doclaynet_large":
        _doclaynet_large(a.shards, a.pages, a.val_pages)


if __name__ == "__main__":
    main()
