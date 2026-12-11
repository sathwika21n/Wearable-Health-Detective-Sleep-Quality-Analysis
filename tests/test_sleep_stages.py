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


@pytest.mark.parametrize(
    ("enabled", "source", "expected"),
    [
        (False, "Rule-based", None),
        (True, "AI-generated", "Deep sleep was shorter"),
        (True, "Rule-based (AI unavailable)", "AI feedback is unavailable"),
        (True, "Rule-based (AI fallback)", "AI feedback is unavailable"),
    ],
)
def test_timeline_explanations_and_conditional_ai(enabled, source, expected):
    app = AppTest.from_string(f"""
import pandas as pd
from insights import NightSummary
from sleep_stages import show_sleep_stages
data = pd.DataFrame([
    ("2020-01-01", "total_sleep_min", "min", 400),
    ("2020-01-02", "total_sleep_min", "min", 420),
], columns=["night_date", "metric", "unit", "observed_value"])
summary = NightSummary("summary", timeline_details=["Deep sleep was shorter"])
show_sleep_stages(data, "2020-01-02", {enabled}, summary, {source!r})
""")
    app.run(timeout=30)
    assert not app.exception
    assert any("previous recorded night, 2020-01-01" in item.value for item in app.caption)
    assert any("no single recommended duration" in item.value for item in app.caption)
    assert any("at least 7 hours" in item.value for item in app.markdown)
    assert any("AI-assisted highlights" in item.value for item in app.markdown) is enabled
    text = [item.value for item in app.markdown] + [item.value for item in app.info]
    if expected:
        assert any(expected in value for value in text)
    if source != "AI-generated":
        assert not any("Deep sleep was shorter" in value for value in text)


def test_ai_without_timeline_claim_explains_why():
    app = AppTest.from_string("""
import pandas as pd
from insights import NightSummary
from sleep_stages import show_sleep_stages
data = pd.DataFrame([
    ("2020-01-02", "total_sleep_min", "min", 420),
], columns=["night_date", "metric", "unit", "observed_value"])
show_sleep_stages(data, "2020-01-02", True, NightSummary("summary"), "AI-generated")
""")
    app.run(timeout=30)
    assert not app.exception
    assert any("did not select a sleep or heart-rate highlight" in item.value for item in app.info)
