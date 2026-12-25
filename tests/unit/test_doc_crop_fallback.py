"""With doc_crop, a sure answer on the whole image beats an unsure one on the cut-out part."""
import numpy as np
import pytest

import docangle.pipeline as P
from docangle import DocumentOrientationPipeline, PipelineConfig
from docangle.pipeline import Result


@pytest.mark.parametrize("crop, whole, expected, runs", [
    ((10.0, False), None, 10.0, 1),              # a sure crop: the whole image is not analysed
    ((10.0, True), (20.0, False), 20.0, 2),
    ((10.0, True), (20.0, True), 10.0, 2),
    ((None, True), (20.0, True), 20.0, 2),
])
def test_which_answer_is_kept(monkeypatch, crop, whole, expected, runs):
    pipe, seen = DocumentOrientationPipeline(PipelineConfig(doc_crop=True)), []

    def analyze(gray):
        seen.append(gray.shape)
        angle, review = crop if gray.shape == (300, 200) else whole
        return Result(angle=angle, confidence=0.5, quality="", needs_review=review)
    monkeypatch.setattr(pipe, "_analyze", analyze)
    monkeypatch.setattr(P, "find_document", lambda gray, **kw: (100, 100, 300, 400))
    assert pipe.analyze(np.zeros((1000, 800), np.uint8)).angle == expected
    assert len(seen) == runs
