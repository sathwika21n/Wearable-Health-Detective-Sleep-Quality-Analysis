"""Tests for the bedtime-regularity extra."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.regularity import add_regularity, compared_with_others, compared_with_self, minutes_off  # noqa: E402


def test_same_late_bedtime_every_night_is_regular():
    assert minutes_off(np.array([5.0] * 10)) == 0
    assert minutes_off(np.array([-1.0, 0.0, 1.0])) == 40


def test_each_person_needs_seven_nights():
    nights = pd.DataFrame({"participant_id": ["a"] * 7 + ["b"] * 6, "bedtime": [1.0] * 13})
    result = add_regularity(nights)["minutes_off"]
    assert result.notna().tolist() == [False] * 6 + [True] + [False] * 6


def test_wording():
    typical = pd.Series([40.0, 50.0, 60.0, 70.0])
    assert "more regular than most" in compared_with_others(20, typical)
    assert "less regular than most" in compared_with_others(90, typical)
    assert "about as regular" in compared_with_others(55, typical)
    assert "about the same" in compared_with_self(50, 55)
    assert "less regular than usual for you" in compared_with_self(80, 55)


def test_one_blank_bedtime_does_not_hide_the_result():
    bedtimes = [1.0, 1.5, 0.5] * 4 + [1.0, np.nan]
    nights = pd.DataFrame({"participant_id": "a", "bedtime": bedtimes})
    assert add_regularity(nights)["minutes_off"].iloc[-1] == minutes_off(np.array(bedtimes[:-1]))
    # Six recorded bedtimes in the window are still too few.
    few = pd.DataFrame({"participant_id": "a", "bedtime": [1.0] * 6 + [np.nan] * 8})
    assert add_regularity(few)["minutes_off"].isna().all()
