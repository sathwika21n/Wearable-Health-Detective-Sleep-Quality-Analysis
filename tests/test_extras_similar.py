"""Tests for the similar-nights extra."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.similar import COMPARED, comparison_table, likeness, similar_nights  # noqa: E402


def make_nights(levels):
    """One night per number; every measurement on that night has that value."""
    dates = pd.date_range("2026-01-01", periods=len(levels)).strftime("%Y-%m-%d")
    return pd.DataFrame({"night_date": dates, **{column: [float(v) for v in levels] for column in COMPARED}})


def test_closest_earlier_nights_come_first():
    nights = make_nights([*range(1, 16), 4.1, 4.1])
    found = similar_nights(nights, "2026-01-16")
    assert found["night_date"].tolist() == ["2026-01-04", "2026-01-05", "2026-01-03"]


def test_needs_enough_earlier_nights_and_a_complete_night():
    nights = make_nights(range(1, 17))
    assert similar_nights(nights, "2026-01-10").empty
    nights.loc[15, "heart_rate"] = float("nan")
    assert similar_nights(nights, "2026-01-16").empty


def test_measurement_that_never_changes_is_ignored():
    nights = make_nights([*range(1, 16), 4.1])
    nights["awake_min"] = 30.0
    assert similar_nights(nights, "2026-01-16")["apart"].notna().all()


def test_table_and_wording():
    nights = make_nights([1, 2])
    table = comparison_table(nights.iloc[1], nights.iloc[:1])
    assert table.columns.tolist() == ["Measurement", "Selected night", "Jan 01, 2026"]
    assert table.loc[0, "Selected night"] == "2:00 AM"
    assert [likeness(x) for x in (0.4, 0.8, 1.2)] == ["Very alike", "Somewhat alike", "Not much alike"]


def test_identical_earlier_nights_give_no_match_instead_of_a_guess():
    columns = list(COMPARED)
    same = {column: 1.0 for column in columns}
    rows = [dict(same, night_date=f"2026-01-{day:02d}") for day in range(1, 15)]
    rows.append(dict({column: 9.0 for column in columns}, night_date="2026-01-15"))
    assert similar_nights(pd.DataFrame(rows), "2026-01-15").empty
