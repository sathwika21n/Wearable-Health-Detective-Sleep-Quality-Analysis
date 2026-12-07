"""Tests for the nightly data shared by the extras."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.nights import clock, compare_with_recent, read_nights  # noqa: E402


def write_sleep_file(folder, bedtimes, dates):
    oura = folder / "par_1" / "oura"
    oura.mkdir(parents=True)
    pd.DataFrame({
        "date": dates, "bedtime_start_midnight_delta": bedtimes, "total": 25200, "deep": 3600, "rem": 3600,
        "awake": 1800, "hr_average": 60, "rmssd": 50, "breath_average": 15, "temperature_delta": 0.1,
    }).to_csv(oura / "sleep.csv", index=False)


def test_duplicates_and_daytime_sleeps_are_dropped(tmp_path):
    write_sleep_file(
        tmp_path, [-1800, 3600, 3600, 14 * 3600],
        ["2026-01-02", "2026-01-01", "2026-01-01", "2026-01-03"],
    )
    nights = read_nights(tmp_path)
    assert nights["night_date"].tolist() == ["2026-01-01", "2026-01-02"]
    assert nights["bedtime"].tolist() == [1.0, -0.5]
    assert nights["total_sleep_min"].tolist() == [420, 420]


def test_no_files_gives_an_empty_table(tmp_path):
    assert read_nights(tmp_path).empty


def test_a_night_is_compared_only_with_earlier_nights():
    result = compare_with_recent(pd.Series([10.0, 12.0, 14.0, 20.0]))
    assert result["usual"].isna().tolist() == [True, True, True, False]
    assert result.loc[3, "usual"] == 12
    assert result.loc[3, "steps"] == pytest.approx(4)


def test_identical_earlier_nights_give_no_comparison():
    assert pd.isna(compare_with_recent(pd.Series([10.0] * 5)).loc[4, "steps"])


@pytest.mark.parametrize("hours, text", [
    (19591 / 3600, "5:26 AM"), (-0.5, "11:30 PM"), (0, "12:00 AM"), (12.25, "12:15 PM"), (7320 / 3600, "2:02 AM"),
])
def test_clock(hours, text):
    assert clock(hours) == text
