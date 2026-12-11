"""Tests for the late-bedtime extra."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.late_bedtime import add_lateness, bedtime_sentence, more_or_less, sleep_after_late_nights  # noqa: E402


def make_nights(bedtimes, sleep=420.0, participant="par_1"):
    return pd.DataFrame({
        "participant_id": participant,
        "night_date": pd.date_range("2026-01-01", periods=len(bedtimes)).strftime("%Y-%m-%d"),
        "bedtime": [float(b) for b in bedtimes],
        "total_sleep_min": sleep,
    })


def test_usual_bedtime_is_personal_and_uses_earlier_nights_only():
    nights = add_lateness(pd.concat([make_nights([5] * 7 + [5.5]), make_nights([0] * 7 + [5.5], participant="par_2")]))
    last = nights.groupby("participant_id").last()
    assert last.loc["par_1", "hours_later"] == 0.5
    assert last.loc["par_2", "hours_later"] == 5.5
    assert nights.groupby("participant_id").head(7)["hours_later"].isna().all()


def test_sleep_on_late_nights_needs_enough_nights():
    nights = add_lateness(make_nights([0] * 20 + [3] * 5))
    nights.loc[nights["bedtime"].eq(3), "total_sleep_min"] = 360.0
    assert sleep_after_late_nights(nights).loc["par_1", "difference"] == -60
    assert sleep_after_late_nights(nights.iloc[:-1]).empty


def test_wording():
    assert "close to your usual bedtime" in bedtime_sentence(0.7, 5.4, 4.8)
    assert "2 h later than usual for you" in bedtime_sentence(2, 2, 0)
    assert "2 h earlier than usual for you" in bedtime_sentence(-2, -2, 0)
    assert more_or_less(-54.4) == "54 min less"


def test_nights_without_a_sleep_reading_do_not_count_toward_the_minimum():
    nights = add_lateness(make_nights([1.0] * 10 + [3.0] * 5 + [1.0] * 5))
    nights.loc[nights.index[10:15], "total_sleep_min"] = float("nan")  # the five late nights
    assert sleep_after_late_nights(nights).empty
