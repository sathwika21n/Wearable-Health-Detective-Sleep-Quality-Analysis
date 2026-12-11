"""Tests for the HRV and breathing-rate extra."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.vitals import range_sentence, with_usual_range  # noqa: E402


def test_usual_range_comes_from_earlier_nights():
    nights = pd.DataFrame({"night_date": list("abcd"), "hrv": [48.0, 50.0, 52.0, 90.0]})
    last = with_usual_range(nights, "hrv").iloc[-1]
    assert (last["low"], last["high"]) == (46, 54)


def test_range_sentence():
    assert range_sentence(50, 46, 54) == "Within your usual range."
    assert range_sentence(45, 46, 54) == "Below your usual range."
    assert range_sentence(55, 46, 54) == "Above your usual range."
    assert "Not enough" in range_sentence(55, float("nan"), float("nan"))
    assert "Not recorded" in range_sentence(float("nan"), 46, 54)


def test_range_sentence_agrees_with_the_rounded_numbers_shown():
    assert range_sentence(15.50, 14.0, 15.48, decimals=1) == "Within your usual range."


def test_a_flat_baseline_is_compared_not_reported_as_short_history():
    nights = pd.DataFrame({"night_date": [f"2026-01-{day:02d}" for day in range(1, 9)], "hrv": [50.0] * 7 + [51.0]})
    tonight = with_usual_range(nights, "hrv").iloc[-1]
    assert range_sentence(tonight["value"], tonight["low"], tonight["high"]) == "Above your usual range."
