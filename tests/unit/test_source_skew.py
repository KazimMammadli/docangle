"""The benchmark scores a case against the angle of the text, not only the angle the simulator applied."""
import pytest

pytest.importorskip("bench.datasets")
from bench import datasets  # noqa: E402
from bench.metrics import summarize  # noqa: E402


def test_true_angle_adds_the_source_skew_and_wraps(monkeypatch):
    monkeypatch.setattr(datasets, "SOURCE_SKEW", {"p/tilted.png": -7.0, "p/curved.png": None})
    assert datasets.true_angle("p", "/x/tilted.png", 30.0) == (23.0, True)
    assert datasets.true_angle("p", "/x/tilted.png", -175.0) == (178.0, True)
    assert datasets.true_angle("p", "/x/straight.png", 30.0) == (30.0, True)
    assert datasets.true_angle("p", "/x/curved.png", 30.0) == (30.0, False)


def test_pages_without_an_exact_angle_count_for_flips_only():
    rec = dict(conf=1.0, review=False, ms=1.0, gt=0.0)
    s = summarize([dict(rec, pred=0.0), dict(rec, pred=6.0, exact=False), dict(rec, pred=180.0, exact=False)])
    assert s["n"] == 3 and s["n_fine"] == 1 and s["le1"] == 100.0 and s["max"] == 0.0
    assert s["flip"] == pytest.approx(100 / 3) and s["accepted_flip_n"] == 1
