"""Tests for scripts/known_change_test.py and the extra that shows its results."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "frontend"))

from extras.known_changes import chart_rows, describe_change  # noqa: E402
from known_change_test import catch_rate, normal_nights, run_test  # noqa: E402


def night(observed=420.0, baseline=420.0, std=30.0, status="normal", window="7_days", metric="total_sleep_min"):
    return {
        "metric": metric, "metric_label": "Total sleep", "unit": "min", "observed_value": observed,
        "baseline_value": baseline, "baseline_std": std, "status": status, "baseline_window": window,
    }


def test_only_normal_nights_from_the_7_night_window_are_used():
    table = pd.DataFrame([
        night(), night(status="change"), night(window="14_days"), night(std=0.0), night(status="missing"),
    ])
    assert len(normal_nights(table)) == 1


def test_catch_rate_counts_nights_at_or_past_the_limit():
    nights = pd.DataFrame([night(), night(observed=400.0), night(std=60.0)])
    assert catch_rate(nights, -60) == (3, 2)
    assert catch_rate(nights, 0) == (3, 0)


def test_nights_that_cannot_take_the_full_change_are_left_out():
    short = night(observed=20.0, baseline=20.0, std=15.0)
    nights = pd.DataFrame([short, night(observed=420.0, baseline=420.0, std=15.0)])
    # Only the 420-minute night can lose 60 minutes, and it is flagged.
    assert catch_rate(nights, -60) == (1, 1)
    assert catch_rate(nights, -20) == (2, 0)  # both can lose 20 minutes; neither crosses the limit
    assert catch_rate(nights, -60, can_be_negative=True) == (2, 2)


def test_run_test_gives_one_row_per_change():
    results = run_test(pd.DataFrame([night(), night()]), {"total_sleep_min": [-30, -60], "rem_sleep_min": [-30]})
    assert results["change"].tolist() == [-30, -60]
    assert results["percent_caught"].tolist() == [0.0, 100.0]


def test_results_are_described_in_plain_words():
    assert describe_change("Total sleep", -90, "min") == "Total sleep, 1 h 30 min less"
    assert describe_change("Temperature deviation", 0.5, "°C") == "Temperature deviation, 0.5 °C higher"
    assert describe_change("Observed awakenings", 2, "count") == "Observed awakenings, 2 more"
    rows = chart_rows(run_test(pd.DataFrame([night()]), {"total_sleep_min": [-60]}))
    assert rows["share_text"].tolist() == ["100%"]
