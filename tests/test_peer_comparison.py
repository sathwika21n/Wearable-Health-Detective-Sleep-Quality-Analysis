"""Tests for same-date participant comparisons."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from peer_comparison import compare_peers  # noqa: E402


def make_data():
    return pd.DataFrame([
        ("a", "2020-01-01", "total_sleep_min", "min", 400),
        ("a", "2020-01-02", "total_sleep_min", "min", 420),
        ("a", "2020-01-03", "total_sleep_min", "min", 440),
        ("b", "2020-01-01", "total_sleep_min", "min", 300),
        ("b", "2020-01-02", "total_sleep_min", "min", None),
        ("b", "2020-01-03", "total_sleep_min", "min", 340),
        ("c", "2020-01-01", "total_sleep_min", "min", 500),
        ("c", "2020-01-04", "total_sleep_min", "min", 999),
        ("d", "2021-01-01", "total_sleep_min", "min", 900),
    ], columns=["participant_id", "night_date", "metric", "unit", "observed_value"])


def test_comparison_only_uses_shared_dates_and_respects_range():
    trend, count, unit = compare_peers(
        make_data(), "a", "total_sleep_min", "2020-01-01", "2020-01-04"
    )
    assert unit == "min"
    assert count == 2
    assert trend["night_date"].dt.strftime("%Y-%m-%d").tolist() == ["2020-01-01", "2020-01-03"]
    assert trend["participant_value"].tolist() == [400, 440]
    assert trend["peer_mean"].tolist() == [400, 340]
    assert trend["peer_count"].tolist() == [2, 1]
    narrower, count, _ = compare_peers(
        make_data(), "a", "total_sleep_min", "2020-01-03", "2020-01-03"
    )
    assert len(narrower) == count == 1
    assert narrower.iloc[0]["peer_mean"] == 340


def test_no_shared_date_or_only_missing_values_returns_empty():
    trend, count, _ = compare_peers(
        make_data(), "a", "total_sleep_min", "2020-01-02", "2020-01-02"
    )
    assert trend.empty
    assert count == 0


def test_duplicate_nights_and_inconsistent_units_are_rejected():
    data = make_data()
    with pytest.raises(ValueError, match="Duplicate"):
        compare_peers(pd.concat([data, data.iloc[[0]]]), "a", "total_sleep_min", "2020-01-01", "2020-01-03")
    data.loc[data["participant_id"].eq("b"), "unit"] = "hours"
    with pytest.raises(ValueError, match="inconsistent units"):
        compare_peers(data, "a", "total_sleep_min", "2020-01-01", "2020-01-03")


def test_dashboard_shows_same_date_feedback():
    app = AppTest.from_string("""
import pandas as pd
from peer_comparison import show_peer_comparison

data = pd.DataFrame([
    ("a", "2020-01-01", "total_sleep_min", "min", 400),
    ("a", "2020-01-02", "total_sleep_min", "min", 440),
    ("b", "2020-01-01", "total_sleep_min", "min", 300),
    ("b", "2020-01-02", "total_sleep_min", "min", 340),
    ("c", "2021-01-01", "total_sleep_min", "min", 900),
], columns=["participant_id", "night_date", "metric", "unit", "observed_value"])
show_peer_comparison(data, "a")
""")
    app.run(timeout=30)
    assert not app.exception
    assert not app.get("file_uploader")
    assert any("420.0 min" in item.value and "320.0 min" in item.value for item in app.markdown)
    assert any("2 matching nights" in item.value for item in app.markdown)
    assert any("1 other participant contributed" in item.value for item in app.caption)


def test_dashboard_explains_when_there_are_no_matching_dates():
    app = AppTest.from_string("""
import pandas as pd
from peer_comparison import show_peer_comparison
data = pd.DataFrame([
    ("a", "2020-01-01", "total_sleep_min", "min", 400),
    ("b", "2021-01-01", "total_sleep_min", "min", 300),
], columns=["participant_id", "night_date", "metric", "unit", "observed_value"])
show_peer_comparison(data, "a")
""")
    app.run(timeout=30)
    assert not app.exception
    assert any("No matching dates" in item.value for item in app.info)
