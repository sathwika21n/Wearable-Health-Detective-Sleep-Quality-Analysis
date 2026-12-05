"""Tests for previous-night sleep-stage explanations."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from sleep_stages import stage_comparison  # noqa: E402


def sample_data():
    return pd.DataFrame([
        ("2020-01-01", "deep_sleep_min", "min", 50),
        ("2020-01-02", "total_sleep_min", "min", 400),
        ("2020-01-02", "deep_sleep_min", "min", None),
        ("2020-01-02", "rem_sleep_min", "min", 90),
        ("2020-01-04", "total_sleep_min", "min", 420),
        ("2020-01-04", "deep_sleep_min", "min", 80),
        ("2020-01-04", "rem_sleep_min", "min", 90.5),
        ("2020-01-04", "awake_min", "min", 20),
        ("2020-01-05", "deep_sleep_min", "min", 999),
    ], columns=["night_date", "metric", "unit", "observed_value"])


def test_previous_recorded_night_and_missing_values_not_bridged():
    result, previous = stage_comparison(sample_data(), "2020-01-04")
    assert previous == "2020-01-02"
    rows = result.set_index("Stage")
    assert rows.loc["Deep", "Previous recorded night"] == "Not recorded"
    assert rows.loc["Deep", "Difference"] == "Not available"
    assert rows.loc["REM", "Difference"] == "0.5 min more"
    assert rows.loc["Total sleep", "Difference"] == "20 min more"
    assert rows.loc["Awake", "Selected night"] == "20 min"


def test_first_night_has_no_prior_and_duplicate_or_wrong_units_fail():
    data = sample_data()
    result, previous = stage_comparison(data, "2020-01-01")
    assert previous is None
    assert set(result["Difference"]) == {"Not available"}
    with pytest.raises(ValueError, match="Duplicate"):
        stage_comparison(pd.concat([data, data.iloc[[0]]]), "2020-01-02")
    data.loc[data["night_date"].eq("2020-01-04"), "unit"] = "hours"
    with pytest.raises(ValueError, match="minutes"):
        stage_comparison(data, "2020-01-04")


@pytest.mark.parametrize("enabled", [False, True])
def test_timeline_explanations_and_conditional_habits(enabled):
    app = AppTest.from_string(f"""
import pandas as pd
from sleep_stages import show_sleep_stages
data = pd.DataFrame([
    ("2020-01-01", "total_sleep_min", "min", 400),
    ("2020-01-02", "total_sleep_min", "min", 420),
], columns=["night_date", "metric", "unit", "observed_value"])
show_sleep_stages(data, "2020-01-02", {enabled})
""")
    app.run(timeout=30)
    assert not app.exception
    assert any("previous recorded night, 2020-01-01" in item.value for item in app.caption)
    assert any("no single recommended duration" in item.value for item in app.caption)
    assert any("at least 7 hours" in item.value for item in app.markdown)
    assert any("General sleep habits" in item.value for item in app.markdown) is enabled
    if enabled:
        assert any("not AI-generated or stage-specific" in item.value for item in app.caption)
