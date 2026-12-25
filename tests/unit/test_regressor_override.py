"""The regressor may replace the angle only when it also disagrees about the tilt of the page (then the Fourier tilt followed the background)."""
import numpy as np
import pytest

from docangle import DocumentOrientationPipeline, PipelineConfig

from .helpers import ruled_page


@pytest.mark.parametrize("fourier, regressor, reason", [
    (0.0, 181.0, "AMBIGUOUS_QUADRANT"),
    (0.0, 192.0, "AMBIGUOUS_QUADRANT"),         # the regressor's tilt is coarse: the lines of the page it straightens say 180
    (20.0, 184.0, "REGRESSOR_OVERRIDE"),
])
def test_override_needs_another_axis(monkeypatch, fourier, regressor, reason):
    pipe = DocumentOrientationPipeline(PipelineConfig(doc_crop=False))
    monkeypatch.setattr(pipe._fft, "tilt", lambda gray: fourier)
    monkeypatch.setattr(pipe, "_coarse", lambda gray: (0.0, 0.5, np.full(4, 0.25)))
    monkeypatch.setattr(pipe._regressor, "predict", lambda gray: regressor)
    r = pipe.predict(ruled_page())
    assert reason in r.reasons and r.needs_review and r.fallback_triggered
    assert abs(abs(r.angle) - (180.0 if reason == "REGRESSOR_OVERRIDE" else 0.0)) < 1.0
