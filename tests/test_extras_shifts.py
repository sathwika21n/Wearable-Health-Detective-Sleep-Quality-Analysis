"""Tests for the shifts-in-what's-normal extra."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.shifts import MEASUREMENTS, describe_shifts, find_shifts, shift_summary, with_levels  # noqa: E402


def noise(count, level=60.0, seed=0):
    return level + np.random.default_rng(seed).normal(0, 2, count)


def test_finds_a_lasting_move_and_its_start():
    found = find_shifts(np.concatenate([noise(40), noise(40, level=66, seed=1)]))
    assert len(found) == 1 and abs(found[0] - 40) <= 2


def test_steady_or_short_records_have_no_shift():
    assert find_shifts(noise(120)) == []
    assert find_shifts(np.full(60, 60.0)) == []
    assert find_shifts(np.concatenate([noise(20), noise(20, level=80)])) == []


def test_one_odd_week_is_not_a_shift():
    values = noise(90)
    values[40:47] += 6
    assert find_shifts(values) == []


def test_sentence_names_the_levels_and_date():
    values = np.concatenate([np.full(30, 60.0), np.full(30, 66.0)])
    nights = pd.DataFrame({
        "night_date": pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d"), "heart_rate": values,
    })
    rows = with_levels(nights, "heart_rate")
    assert describe_shifts(rows, "Heart rate", "bpm") == [
        "**Heart rate** went from about 60 bpm to about 66 bpm around January 31, 2026."
    ]


def test_measurements_without_readings_are_not_called_steady():
    nights = pd.DataFrame({column: [float("nan")] * 42 for column in MEASUREMENTS})
    nights["night_date"] = [f"2026-{1 + day // 28:02d}-{1 + day % 28:02d}" for day in range(42)]
    nights["heart_rate"] = noise(42)
    moved, steady, missing = shift_summary(nights)
    assert steady == ["heart_rate"] and not moved
    assert set(missing) == set(MEASUREMENTS) - {"heart_rate"}
