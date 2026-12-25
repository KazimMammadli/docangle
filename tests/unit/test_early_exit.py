"""Clear pages are decided by a first, smaller vote; doubtful ones get every configured view and a closer look."""
import numpy as np
import pytest

from docangle import DocumentOrientationPipeline, PipelineConfig

from .helpers import ruled_page


def _votes(monkeypatch, score, **cfg):
    pipe, calls = DocumentOrientationPipeline(PipelineConfig(**cfg)), []

    def vote(gray, lc_rots, own_rots, close_up=0.0):
        calls.append((tuple(lc_rots), tuple(own_rots), close_up))
        return 0.0, score, None
    monkeypatch.setattr(pipe, "_vote", vote)
    pipe._coarse(ruled_page()[:, :, 0])
    return calls


def test_a_clear_page_needs_only_the_first_vote(monkeypatch):
    assert _votes(monkeypatch, 0.96) == [((0, 2), (0,), 0.0)]


def test_a_doubtful_page_gets_all_views(monkeypatch):
    assert _votes(monkeypatch, 0.94) == [((0, 2), (0,), 0.0), ((0, 1, 2, 3), (0, 2), 1.0)]


def test_the_first_vote_can_be_switched_off(monkeypatch):
    assert _votes(monkeypatch, 1.0, early_exit_score=2.0) == [((0, 1, 2, 3), (0, 2), 1.0)]


def test_the_close_up_shows_four_overlapping_parts_and_can_outvote_the_whole_page(monkeypatch):
    pipe, seen = DocumentOrientationPipeline(PipelineConfig(orient_weight=0.0)), []

    def logpost(gray, rots=(0, 1, 2, 3)):
        seen.append(gray.shape)
        return np.log([0.6, 1e-6, 0.4, 1e-6] if gray.shape == (1000, 700) else [0.1, 1e-6, 0.9, 1e-6])
    monkeypatch.setattr(pipe, "_lcnet_logpost", logpost)
    page = np.zeros((1000, 700), np.uint8)
    assert pipe._vote(page, (0, 2), (0,))[0] == 0.0
    assert pipe._vote(page, (0, 2), (0,), close_up=1.0)[0] == 180.0
    assert seen[-4:] == [(600, 420)] * 4


def test_the_own_classifier_reads_the_close_up_parts_too(monkeypatch):
    pipe = DocumentOrientationPipeline(PipelineConfig(lcnet_weight=0.0))
    monkeypatch.setattr(pipe._orient, "log_posterior", lambda gray, rots, temperature: np.log(
        [0.6, 1e-6, 0.4, 1e-6] if gray.shape == (1000, 700) else [0.1, 1e-6, 0.9, 1e-6]))
    page = np.zeros((1000, 700), np.uint8)
    assert [pipe._vote(page, (0,), (0, 2), close_up=w)[0] for w in (0.0, 1.0)] == [0.0, 180.0]


@pytest.mark.parametrize("bad", [dict(lcnet_weight=0, orient_weight=0), dict(lcnet_crops=()), dict(orient_rots=()), dict(lcnet_rots=())])
def test_a_configuration_without_any_vote_is_refused(bad):
    with pytest.raises(ValueError):
        PipelineConfig(**bad)
