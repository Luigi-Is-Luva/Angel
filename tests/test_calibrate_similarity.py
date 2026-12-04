"""scripts/calibrate_similarity.py: the percentiles and the report.

The measuring itself runs live searches, so only the arithmetic and the report
are tested here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from angel_filter.ranker import SIMILARITY_BOUNDS

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "calibrate_similarity.py"
_spec = importlib.util.spec_from_file_location("calibrate_similarity", _PATH)
calibrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibrate)


def test_percentile_bounds_are_the_5th_and_95th():
    values = [i / 100 for i in range(101)]   # 0.00, 0.01, ... 1.00
    low, high = calibrate.percentile_bounds(values)
    assert low == pytest.approx(0.05)
    assert high == pytest.approx(0.95)


def test_report_suggests_bounds_once_there_are_enough_results():
    values = [0.4 + 0.4 * i / 299 for i in range(300)]   # evenly 0.40 .. 0.80
    text = calibrate.report({"ollama": values}, n_queries=10)

    assert '"ollama": (0.42, 0.78),' in text
    low, high = SIMILARITY_BOUNDS["ollama"]
    assert f"({low:.2f}, {high:.2f})" in text, "the current bounds are shown for comparison"


def test_report_withholds_bounds_from_too_few_results():
    text = calibrate.report({"keyword": [0.1, 0.2, 0.3]}, n_queries=1)

    assert '"keyword":' not in text
    assert "Too few results" in text


def test_report_survives_a_backend_with_no_results():
    text = calibrate.report({"keyword": []}, n_queries=0)
    assert "keyword" in text
