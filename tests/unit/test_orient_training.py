"""The orientation training code: samples, pairs, seeding, resume, export, the leakage guard and the DocLayNet pools."""
import glob
import json
import os
import subprocess
import zipfile

import cv2
import numpy as np
import onnxruntime as ort
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from src import export_orientation, orient_data as od, prep_external as pe, train_orientation as tr  # noqa: E402

BEFORE_CLOSE_UPS = "3af7000b72081cc8b7ea1a891aaf97aef2a64ebe"


def banded_page(h=1000, w=700):
    """Upright page whose lines are a black band over a grey one, so that any part of it shows which way is up."""
    g = np.full((h, w), 255, np.uint8)
    for y in range(20, h - 40, 42):
        g[y:y + 12, 30:w - 30] = 0
        g[y + 12:y + 18, 30:w - 30] = 150
    return g


def turns(sample):
    """CCW quarter turns of the banded page in ``sample``: going down the upright page, the steep step is the darkening one."""
    d = sample.astype(np.float64)
    dy, dx = (np.diff(d, axis=0) ** 3).sum(), (np.diff(d, axis=1) ** 3).sum()
    if abs(dy) > abs(dx):
        return 0 if dy < 0 else 2
    return 1 if dx < 0 else 3


def write_pool(folder, pages):
    os.makedirs(folder, exist_ok=True)
    for name, g in pages.items():
        cv2.imwrite(os.path.join(folder, f"{name}.png"), g)
    return str(folder)


def blocks(seed):
    """A page unlike every other seed's for the perceptual hash."""
    return cv2.resize(np.random.default_rng(seed).integers(0, 256, (20, 16), np.uint8), (240, 320), interpolation=cv2.INTER_NEAREST)


def test_samples_without_close_ups_are_bit_identical_to_the_previous_generator():
    src = subprocess.run(["git", "show", f"{BEFORE_CLOSE_UPS}:src/orient_data.py"], cwd=od.ROOT, capture_output=True, encoding="utf-8")
    if src.returncode:
        pytest.skip("this clone does not hold the revision to compare with")
    old = {"__file__": od.__file__, "__name__": "old_orient_data"}
    exec(compile(src.stdout, "old_orient_data", "exec"), old)
    bgs = [np.full((300, 300), 90, np.uint8), cv2.resize(blocks(1), (1200, 1200))]
    pages = [banded_page(), banded_page(364, 272)]
    for seed in range(40):
        before, now = np.random.default_rng(seed), np.random.default_rng(seed)
        a = old["make_sample"](pages[seed % 2], seed // 2 % 4, before, bgs)
        b = od.make_sample(pages[seed % 2], seed // 2 % 4, now, bgs)
        assert np.array_equal(a, b) and before.random() == now.random(), seed


def test_close_up_is_a_part_of_the_straightened_page_and_keeps_the_direction(monkeypatch):
    page, sizes, real = banded_page(), [], od._close_up

    def spy(img, clean, rng):
        part = real(img, clean, rng)
        sizes.append(np.divide(part.shape, img.shape))
        return part
    monkeypatch.setattr(od, "_close_up", spy)
    for seed in range(24):
        assert turns(od.make_sample(page, seed % 4, np.random.default_rng(seed), [], 160, close_up=1.0)) == seed % 4, seed
    assert len(sizes) == 24 and np.min(sizes) > 0.49 and np.max(sizes) <= 0.75
    blank = np.full((500, 400), 255, np.uint8)
    assert real(blank, blank, np.random.default_rng(0)) is blank          # no ink anywhere: the whole page


def test_dataset_labels_follow_the_page_and_its_half_turned_copy(tmp_path):
    pool = glob.glob(write_pool(tmp_path, {"p": banded_page()}) + "/*.png")
    ds = od.OrientationDataset([pool], [1], 8, 160, bg_dir=str(tmp_path), close_up=0.5)
    x, y, _ = zip(*[ds[i] for i in range(8)])
    xx, yy = tr.half_turns(torch.stack(x), torch.tensor(y))
    assert xx.dtype == torch.uint8 and len(xx) == 16
    assert [turns(s[0].numpy()) for s in xx] == [(-c) % 4 for c in yy.tolist()]


def test_a_sample_depends_on_seed_and_index_only(tmp_path):
    pool = glob.glob(write_pool(tmp_path, {"p": banded_page()}) + "/*.png")

    def draw(seed, i):
        return od.OrientationDataset([pool], [1], 4, 64, seed=seed, bg_dir=str(tmp_path), close_up=0.5)[i][0]
    assert torch.equal(draw(3, 5), draw(3, 5))
    assert not torch.equal(draw(3, 5), draw(3, 9))          # the same place in the next epoch
    assert not torch.equal(draw(3, 5), draw(4, 5))


@pytest.fixture
def cpu_one_thread(monkeypatch):          # CPU even next to a GPU; a larger thread pool takes seconds to warm up on tiny models
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_resumed_run_gives_the_weights_of_an_uninterrupted_one(tmp_path, monkeypatch, cpu_one_thread):
    monkeypatch.setattr(od, "CACHE", str(tmp_path))
    monkeypatch.setattr(od, "ROOT", str(tmp_path))          # no background textures
    for pool in ("tr", "va"):
        write_pool(tmp_path / pool, {"a": banded_page(300, 220), "b": banded_page(260, 200)})
    torch.manual_seed(0)
    torch.save({"model": tr.OrientNet(pretrained=False).state_dict()}, tmp_path / "init.pt")
    args = ["--epochs", "2", "--samples", "8", "--batch", "4", "--size", "64", "--train-pools", "tr:1", "--val-pools", "va:1",
            "--select", "va", "--val-samples", "8", "--init", str(tmp_path / "init.pt"), "--pairs", "--close-up", "0.5",
            "--workers", "0", "--min-free-gb", "0"]
    drawn, item, evaluate, evaluated = [], od.OrientationDataset.__getitem__, tr.evaluate, []

    def spy(ds, i):
        if ds.seed == 0:          # the training set
            drawn.append(i)
        return item(ds, i)
    monkeypatch.setattr(od.OrientationDataset, "__getitem__", spy)
    tr.main(args + ["--out", str(tmp_path / "full")])
    assert drawn == list(range(8))          # 4 per epoch (paired), and the second epoch draws new ones

    def stopped(*a):          # the session dies in the second epoch
        if evaluated:
            raise RuntimeError("stopped")
        evaluated.append(1)
        return evaluate(*a)
    monkeypatch.setattr(tr, "evaluate", stopped)
    cut = ["--out", str(tmp_path / "cut")]
    with pytest.raises(RuntimeError):
        tr.main(args + cut)
    monkeypatch.setattr(tr, "evaluate", evaluate)
    with pytest.raises(SystemExit, match="lr"):
        tr.main(args + cut + ["--resume", "--lr", "0.1"])
    tr.main(args + cut + ["--resume"])
    a, b = (torch.load(tmp_path / f"{n}_last.pt", weights_only=False) for n in ("full", "cut"))
    assert a["epoch"] == b["epoch"] == 2
    for x, y in ((a["model"], b["model"]), (a["resume"]["model"], b["resume"]["model"])):          # averaged and raw weights
        assert all(torch.equal(x[k], y[k]) for k in x)


@pytest.mark.parametrize("backbone", ["mobilenet_v3_large", "mobilenetv4_conv_small.e2400_r224_in1k"])
def test_exported_onnx_matches_torch(tmp_path, backbone):
    if backbone != "mobilenet_v3_large":
        pytest.importorskip("timm")
    torch.save({"model": tr.OrientNet(backbone, pretrained=False).state_dict(), "backbone": backbone, "size": 64, "epoch": 1,
                "val": None}, tmp_path / "m.pt")
    export_orientation.main(str(tmp_path / "m.pt"))          # asserts the parity itself
    inputs = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"]).get_inputs()
    assert [(i.name, i.shape) for i in inputs] == [("x", ["n", 1, 64, 64])]


def test_v4_checkpoint_still_loads():
    path = os.path.join(od.ROOT, "models", "orient_cls_v4.pt")
    if not os.path.isfile(path):
        pytest.skip("own weights not installed")
    tr.OrientNet(pretrained=False).load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])


def test_leakage_guard_catches_a_rescaled_re_encoded_copy(tmp_path):
    def text_page(seed, lines=21):          # few lines: mostly white pages of one layout, which must still count as different
        rng, g = np.random.default_rng(seed), np.full((1000, 750), 255, np.uint8)
        for y in range(80, 80 + 40 * lines, 40):
            x = 60
            while x < 640:
                w = int(rng.integers(20, 90))
                cv2.rectangle(g, (x, y), (x + w, y + 14), 0, -1)
                x += w + int(rng.integers(10, 60))
        return g
    def copy(g):
        small = cv2.resize(g, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        return cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 50])[1], cv2.IMREAD_GRAYSCALE)
    seen = write_pool(tmp_path / "eval", {"a": text_page(0), "b": text_page(1, lines=3)})
    train = write_pool(tmp_path / "train", {"copy": copy(text_page(0)), "short": copy(text_page(1, lines=3)),
                                            "other": text_page(2), "other_short": text_page(3, lines=3)})
    assert [os.path.basename(f) for f in pe.leaks([train], [seen])] == ["copy.png", "short.png"]
    with pytest.raises(SystemExit, match="2 train pages"):
        pe.check_leaks([train], [seen])
    os.remove(os.path.join(train, "copy.png"))
    os.remove(os.path.join(train, "short.png"))
    pe.check_leaks([train], [seen])
    with pytest.raises(SystemExit, match="missing"):          # a pool that is not there must not pass as clean
        pe.check_leaks([train], [str(tmp_path / "nowhere")])


def test_pages_are_chosen_evenly_by_category_and_half_from_the_sparse_third():
    pages = [("big", i, i) for i in range(300)] + [("small", i, i) for i in range(30)]
    chosen = pe._choose(pages, 100, np.random.default_rng(0))
    big = [text for cat, _, text in chosen if cat == "big"]
    assert len(set(chosen)) == 100 and len(big) == 70          # the small category gives all 30 it has
    assert sum(text < 100 for text in big) == 35


def test_doclaynet_large_is_split_by_document_and_free_of_evaluation_pages(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(pe, "CACHE", str(tmp_path))
    docs = {cat: [f"{cat}{i}" for i in range(15)] for cat in ("manuals", "patents")}
    page = {(d, n): blocks(100 * i + n) for i, d in enumerate(docs["manuals"] + docs["patents"]) for n in (1, 2)}
    val = [d for names in docs.values() for d in names if pe._is_val(d)]
    leaked, in_ext, in_small_val = [d for d in docs["manuals"] if d not in val][:3]
    assert len(val) > 1

    # DocLayNet-small with one page each for ext_doclaynet, doclaynet_train and doclaynet_val, cut in the seeded order
    monkeypatch.setattr(pe, "EXT", str(tmp_path))
    monkeypatch.setattr(pe, "SMALL_EXT", 1)
    monkeypatch.setattr(pe, "SMALL_TRAIN", 1)
    os.makedirs(tmp_path / "doclaynet_small" / "data")
    with zipfile.ZipFile(tmp_path / "doclaynet_small" / "data" / "dataset_small.zip", "w") as z:
        for k, doc in zip(np.random.default_rng(7).permutation(3), (in_ext, val[0], in_small_val)):
            z.writestr(f"s/images/{k}.png", b"")
            z.writestr(f"s/annotations/{k}.json", json.dumps({"metadata": {"original_filename": f"{doc}.pdf"}}))

    def download(repo, name, revision, local_dir, **_):
        assert revision == pe.DLN_REV
        cat = "manuals" if "00000-of" in name else "patents"
        rows = [{"image": {"bytes": cv2.imencode(".png", page[d, n])[1].tobytes()}, "bboxes": [[10.0, 10.0, 100.0, 20.0]],
                 "category_id": [10], "metadata": {"doc_category": cat, "original_filename": f"{d}.pdf", "page_no": n,
                                                   "coco_width": 1025, "coco_height": 1025}} for d in docs[cat] for n in (1, 2)]
        rows.append(dict(rows[0], bboxes=[], category_id=[], metadata=dict(rows[0]["metadata"], page_no=3)))          # blank page
        path = os.path.join(local_dir, os.path.basename(name))
        pq.write_table(pa.Table.from_pylist(rows), path)
        return path
    monkeypatch.setattr(hub, "hf_hub_download", download)
    for i, pool in enumerate(pe.EVAL_POOLS):
        write_pool(tmp_path / pool, {"other": blocks(9000 + i)})
    write_pool(tmp_path / "ext_funsd", {"same": cv2.resize(page[leaked, 2], (180, 240), interpolation=cv2.INTER_AREA)})
    pe.main(["doclaynet_large", "--shards", "2", "--pages", "200", "--val-pages", "100"])

    def names(split):
        return sorted(os.path.basename(f) for f in glob.glob(str(tmp_path / f"doclaynet_large_{split}" / "*.png")))

    def expected(chosen):
        return sorted(f"{cat}__{d}__p{n}.png" for cat, ds in docs.items() for d in ds for n in (1, 2) if chosen(d, n))
    assert names("train") == expected(lambda d, n: d not in val and d not in (leaked, in_ext, in_small_val))
    assert names("val") == expected(lambda d, n: d in val[1:])
    assert not [f for f in os.listdir(tmp_path) if f.startswith("tmp")]          # shards and staging are gone
