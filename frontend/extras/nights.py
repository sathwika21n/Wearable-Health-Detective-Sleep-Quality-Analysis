"""One row per night from the raw Oura sleep files, shared by several extras."""

from __future__ import annotations

from math import floor
from pathlib import Path

import pandas as pd
import streamlit as st

from insights import format_amount


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ifh_affect"
BACKGROUND_NIGHTS = 7
MINIMUM_NIGHTS = 3  # same as the dashboard's 7-night window
NOON, EVENING = 12, 18  # sleep that starts between these hours is a daytime sleep, not a night
# Turns hours after midnight into clock labels on a chart axis.
CLOCK_LABEL = "((datum.value + 23) % 12 + 1) + ((datum.value + 24) % 24 < 12 ? ' AM' : ' PM')"

# Column here -> (column in sleep.csv, what to divide it by).
COLUMNS = {
    "bedtime": ("bedtime_start_midnight_delta", 3600),  # hours after midnight; 23:00 is -1
    "total_sleep_min": ("total", 60),
    "deep_sleep_min": ("deep", 60),
    "rem_sleep_min": ("rem", 60),
    "awake_min": ("awake", 60),
    "heart_rate": ("hr_average", 1),
    "hrv": ("rmssd", 1),
    "breathing": ("breath_average", 1),
    "temperature": ("temperature_delta", 1),
}


def read_nights(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Every participant's nights, oldest first, without duplicates or daytime sleeps."""
    frames = []
    for path in sorted(data_dir.glob("par_*/oura/sleep.csv")):
        raw = pd.read_csv(path)
        frame = pd.DataFrame({
            "participant_id": path.parents[1].name,
            "night_date": pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d"),
        })
        for name, (source, divisor) in COLUMNS.items():
            frame[name] = pd.to_numeric(raw[source], errors="coerce") / divisor
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["participant_id", "night_date", *COLUMNS])
    nights = pd.concat(frames).dropna(subset=["night_date"])
    nights = nights.drop_duplicates(["participant_id", "night_date"])
    nights = nights.loc[~nights["bedtime"].between(NOON, EVENING)]
    return nights.sort_values(["participant_id", "night_date"]).reset_index(drop=True)


load_nights = st.cache_data(show_spinner=False)(read_nights)


def compare_with_recent(values: pd.Series) -> pd.DataFrame:
    """Each night's usual level and spread, from the 7 nights before it (one person, oldest first)."""
    recent = values.shift().rolling(BACKGROUND_NIGHTS, min_periods=MINIMUM_NIGHTS)
    result = pd.DataFrame({"value": values, "usual": recent.mean(), "spread": recent.std()})
    result["spread"] = result["spread"].where(result["spread"].gt(1e-9))
    result["steps"] = (values - result["usual"]) / result["spread"]
    return result


def project_nights(selection) -> pd.DataFrame | None:
    """All participants' nights, or None (with a message) when they do not fit what is on screen."""
    if not selection.project_data:
        st.info("This extra needs the project's own sleep data, so it is not available for other files.")
        return None
    nights = load_nights()
    if not nights["participant_id"].eq(selection.participant).any():
        st.info("The raw sleep data for this participant was not found.")
        return None
    return nights


def clock(hours: float) -> str:
    """Hours after midnight as a clock time, e.g. 5.44 -> '5:26 AM' and -0.5 -> '11:30 PM'."""
    minutes = floor(hours * 60 + 1e-6) % (24 * 60)  # same minute a clock would show
    hour, minute = divmod(minutes, 60)
    return f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


def show_value(value: float, unit: str) -> str:
    """A measurement as people read it; the unit "clock" means a time of day."""
    if unit == "clock":
        return clock(value)
    if unit in {"bpm", "ms"}:
        return f"{value:.0f} {unit}"
    return format_amount(value, unit)
