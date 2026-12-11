"""Tests for the sensitivity-slider extra."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.sensitivity import flagged_at, night_table  # noqa: E402


def make_rows():
    return pd.DataFrame({
        "metric": ["total_sleep_min", "deep_sleep_min", "rem_sleep_min", "awake_min"],
        "metric_label": ["Total sleep", "Deep sleep", "REM sleep", "Awake time"],
        "unit": "min", "observed_value": [420.0, 60.0, 90.0, 30.0], "baseline_value": [400.0, 90.0, 80.0, 30.0],
        "difference": [20.0, -30.0, 10.0, None], "z_score": [1.2, -2.4, None, None],
        "threshold_type": ["absolute_z_score", "absolute_z_score", "absolute_difference", "absolute_z_score"],
        "threshold_value": [2.0, 2.0, 10.0, 2.0],
        "status": ["normal", "change", "change", "insufficient_history"],
    })


def test_standard_setting_matches_the_saved_flags():
    assert flagged_at(make_rows(), 1.0).tolist() == [False, True, True, False]


def test_stricter_and_looser():
    assert flagged_at(make_rows(), 1.5).tolist() == [False, False, False, False]
    assert flagged_at(make_rows(), 0.5).tolist() == [True, True, True, False]


def test_input_is_not_changed_and_missing_numbers_keep_the_saved_flag():
    rows = make_rows()
    before = rows.copy()
    flagged_at(rows, 0.5)
    pd.testing.assert_frame_equal(rows, before)
    assert flagged_at(rows.drop(columns=["z_score", "threshold_type"]), 0.5).tolist() == [False, True, True, False]


def test_flagged_measurements_come_first():
    rows = make_rows().iloc[:3]
    table = night_table(rows, flagged_at(rows, 1.0))
    assert table["Measurement"].tolist() == ["Deep sleep", "REM sleep", "Total sleep"]
