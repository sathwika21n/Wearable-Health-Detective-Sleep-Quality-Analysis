"""Tests for noticing that the dashboard's results need rebuilding."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from data_loader import results_outdated  # noqa: E402


def test_results_older_than_their_sources_are_outdated(tmp_path):
    results = tmp_path / "results.csv"
    results.write_text("participant_id")
    source = tmp_path / "aligned_data" / "par_1_aligned.csv"
    source.parent.mkdir()
    source.write_text("date")
    os.utime(source, (1_000, 1_000))
    os.utime(results, (2_000, 2_000))
    assert not results_outdated(results, tmp_path)
    os.utime(source, (3_000, 3_000))
    assert results_outdated(results, tmp_path)
    assert not results_outdated(tmp_path / "not_built_yet.csv", tmp_path)
