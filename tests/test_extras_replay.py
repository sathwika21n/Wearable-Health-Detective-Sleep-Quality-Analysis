"""Tests for the night-replay extra."""

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.replay import flagged_text, local_night, replay_times, so_far  # noqa: E402


def make_signals(stages, start="2026-01-02 09:00"):
    return pd.DataFrame({
        "date": "2026-01-02", "datetime_utc": pd.date_range(start, periods=len(stages), freq="5min"),
        "hypnogram_class": stages, "heart_rate": [60.0 + i for i in range(len(stages))],
    })


def test_times_are_local():
    readings = local_night(make_signals(["light"] * 4), "2026-01-02", bedtime=1.0)
    assert readings["start"].iloc[0] == pd.Timestamp("2026-01-02 01:00")
    assert readings["end"].iloc[-1] == pd.Timestamp("2026-01-02 01:20")


def test_steps_cover_the_whole_night():
    readings = local_night(make_signals(["light"] * 4), "2026-01-02", bedtime=1.0)
    assert [t.strftime("%H:%M") for t in replay_times(readings)] == ["01:00", "01:15", "01:20"]


def test_only_past_readings_are_used():
    readings = local_night(make_signals(["awake", "light", "deep", "deep"]), "2026-01-02", bedtime=1.0)
    assert so_far(readings, pd.Timestamp("2026-01-02 01:00"))["stage"] == "—"
    middle = so_far(readings, pd.Timestamp("2026-01-02 01:15"))
    assert (middle["stage"], middle["heart_rate"], middle["asleep"], middle["deep"]) == (
        "Deep", "62 bpm", "10 min", "5 min")
    assert len(middle["seen"]) == 3


def test_flags_are_named_at_the_end():
    rows = pd.DataFrame({"status": ["change", "normal", "change"], "metric_label": ["REM sleep", "Awake time", "Deep sleep"]})
    assert flagged_text(rows).endswith("flagged: REM sleep, deep sleep.")
    assert "nothing unusual" in flagged_text(rows.iloc[[1]])
    assert "not enough data" in flagged_text(rows.assign(status="insufficient_history"))


REPLAY_PAGE = """
import pandas as pd
import streamlit as st
from extras import replay
from extras.page import Selection

rows = pd.DataFrame({"night_date": ["2020-04-11"], "status": ["change"], "metric_label": ["Deep sleep"]})
replay.show(Selection("par_17", "2020-04-11", "7_days", rows, project_data=True))
"""


def test_changing_the_sidebar_stops_a_running_replay():
    app = AppTest.from_string(REPLAY_PAGE, default_timeout=30).run()
    app.session_state["extras_replay_playing"] = "par_17_2020-04-11"
    app.run()
    assert not app.exception
    assert app.session_state["extras_replay_playing"] is None


def test_half_hour_time_zones_are_kept():
    signals = make_signals(["light", "deep"], start="2026-01-01 18:30")  # 00:00 at UTC+5:30
    readings = local_night(signals, "2026-01-02", 0.0)
    assert readings["start"].min() == pd.Timestamp("2026-01-02 00:00")
