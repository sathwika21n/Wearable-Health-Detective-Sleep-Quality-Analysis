"""Extra: step through a recorded night as if the data were arriving live.

Everything shown comes from a saved night. Nothing here is a live reading.
"""

from __future__ import annotations

import time

import altair as alt
import pandas as pd
import streamlit as st

from charts import HEART_RATE_COLOR, STAGE_COLORS, STAGE_ORDER, load_participant_signals, night_signals, stage_runs
from extras.nights import project_nights
from insights import format_amount


TITLE = "Night replay"  # name in the Extras picker
ORDER = 9  # position in the picker


STEP = pd.Timedelta(minutes=15)
EPOCH_MINUTES = 5
SECONDS_PER_STEP = 0.35
POSITION, PLAYING = "extras_replay_position", "extras_replay_playing"


def local_night(signals: pd.DataFrame, night: str, bedtime: float) -> pd.DataFrame:
    """One night's 5-minute readings in the person's local time."""
    readings = night_signals(signals, night)
    if readings.empty:
        return readings
    bedtime_local = pd.Timestamp(night) + pd.Timedelta(hours=bedtime)
    # The recording starts at bedtime, so the gap between the two clocks is the time zone.
    # Real time zones are whole multiples of 15 minutes (UTC+5:30, UTC+5:45), so round to that.
    minutes = 15 * round((bedtime_local - readings["start"].min()).total_seconds() / 900)
    readings[["start", "end"]] += pd.Timedelta(minutes=minutes)
    return readings


def replay_times(readings: pd.DataFrame) -> list[pd.Timestamp]:
    """Every 15 minutes from the start of the night, ending exactly at the last reading."""
    start, end = readings["start"].min(), readings["end"].max()
    return [*pd.date_range(start, end, freq=STEP, inclusive="left"), end]


def so_far(readings: pd.DataFrame, now: pd.Timestamp) -> dict:
    """What a live display could know at this moment; later readings are never used."""
    seen = readings.loc[readings["end"].le(now)]
    asleep = seen["stage"].isin(["Light", "Deep", "REM"]).sum() * EPOCH_MINUTES
    heart_rates = seen["heart_rate"].dropna()
    return {
        "seen": seen,
        "stage": seen["stage"].iloc[-1] if not seen.empty and pd.notna(seen["stage"].iloc[-1]) else "—",
        "heart_rate": f"{heart_rates.iloc[-1]:.0f} bpm" if not heart_rates.empty else "—",
        "asleep": format_amount(asleep, "min"),
        "deep": format_amount(seen["stage"].eq("Deep").sum() * EPOCH_MINUTES, "min"),
    }


def replay_charts(readings: pd.DataFrame, seen: pd.DataFrame) -> tuple[alt.Chart, alt.Chart]:
    """Sleep stages and heart rate so far, on axes that already span the whole night."""
    span = alt.Scale(domain=[str(readings["start"].min()), str(readings["end"].max())])
    x = alt.X("start:T", title=None, scale=span, axis=alt.Axis(format="%-I %p", tickCount=8))
    side = alt.Axis(minExtent=40, maxExtent=40)  # same width on both charts, so the hours line up
    stages = alt.Chart(stage_runs(seen)).mark_rect().encode(
        x=x, x2="end:T",
        y=alt.Y("stage:N", title="Sleep stage", sort=STAGE_ORDER, scale=alt.Scale(domain=STAGE_ORDER), axis=side),
        color=alt.Color("stage:N", scale=alt.Scale(domain=STAGE_ORDER, range=STAGE_COLORS), legend=None),
        tooltip=[
            alt.Tooltip("stage:N", title="Stage"),
            alt.Tooltip("start:T", title="From", format="%-I:%M %p"),
            alt.Tooltip("end:T", title="To", format="%-I:%M %p"),
        ],
    ).properties(height=170)
    rates = readings["heart_rate"].dropna()
    domain = [rates.min() - 3, rates.max() + 3] if not rates.empty else [40, 100]
    heart_rate = alt.Chart(seen.dropna(subset=["heart_rate"])).mark_line(color=HEART_RATE_COLOR, strokeWidth=2).encode(
        x=x, detail="segment:O",
        y=alt.Y("heart_rate:Q", title="Heart rate (bpm)", scale=alt.Scale(domain=domain), axis=side),
        tooltip=[
            alt.Tooltip("start:T", title="Time", format="%-I:%M %p"),
            alt.Tooltip("heart_rate:Q", title="Heart rate (bpm)", format=".0f"),
        ],
    ).properties(height=170)
    return stages, heart_rate


def flagged_text(rows: pd.DataFrame) -> str:
    """What the dashboard's normal check said once the night was over."""
    if not rows["status"].isin({"normal", "change"}).any():
        return "The night is over. There was not enough data to compare it with earlier nights."
    flagged = rows.loc[rows["status"].eq("change"), "metric_label"]
    if flagged.empty:
        return "The night is over. The dashboard found nothing unusual compared with earlier nights."
    return f"The night is over. The dashboard flagged: {', '.join(flagged.str.lower().str.replace('rem ', 'REM '))}."


def draw(readings: pd.DataFrame, now: pd.Timestamp, flags: pd.DataFrame) -> None:
    known = so_far(readings, now)
    st.markdown(f"#### {now.strftime('%I:%M %p').lstrip('0')}")
    columns = st.columns(4)
    columns[0].metric("Sleep stage", known["stage"])
    columns[1].metric("Heart rate", known["heart_rate"])
    columns[2].metric("Asleep so far", known["asleep"])
    columns[3].metric("Deep sleep so far", known["deep"])
    for chart in replay_charts(readings, known["seen"]):
        st.altair_chart(chart, use_container_width=True)
    if now >= readings["end"].max():
        st.success(flagged_text(flags))
    else:
        st.info("The night is still going. The dashboard compares it with earlier nights once it is over.")


def set_playing(night_key: str, playing: bool, restart_at: int | None = None) -> None:
    """Remember whether the replay is running; start over if it already reached the end."""
    position = f"{POSITION}_{night_key}"
    if restart_at is not None and st.session_state.get(position, 0) >= restart_at:
        st.session_state[position] = 0
    st.session_state[PLAYING] = night_key if playing else None


@st.fragment
def player(readings: pd.DataFrame, flags: pd.DataFrame, night_key: str) -> None:
    """Draw one moment. While playing, move one step forward and draw again."""
    times = replay_times(readings)
    last = len(times) - 1
    position = f"{POSITION}_{night_key}"
    playing = st.session_state.get(PLAYING) == night_key
    if playing:
        st.session_state[position] = min(st.session_state.get(position, 0) + 1, last)
    buttons = st.columns([1, 1, 6])
    buttons[0].button(
        "▶ Play", key="extras_replay_play", use_container_width=True, disabled=playing,
        on_click=set_playing, args=(night_key, True, last),
    )
    buttons[1].button(
        "⏸ Pause", key="extras_replay_pause", use_container_width=True, disabled=not playing,
        on_click=set_playing, args=(night_key, False),
    )
    step = st.select_slider(
        "Or move through the night yourself", range(last + 1), key=position,
        on_change=set_playing, args=(night_key, False),
        format_func=lambda number: times[number].strftime("%I:%M %p").lstrip("0"),
    )
    draw(readings, times[step], flags)
    if playing:
        if step == last:
            st.session_state[PLAYING] = None
        else:
            time.sleep(SECONDS_PER_STEP)
        st.rerun(scope="fragment")


def show(selection) -> None:
    st.markdown("### Night replay")
    st.warning("**This is a replay of a recorded night, not live data.**", icon="⏪")
    nights = project_nights(selection)
    if nights is None:
        return
    tonight = nights.loc[
        nights["participant_id"].eq(selection.participant) & nights["night_date"].eq(selection.night)
    ]
    signals = load_participant_signals(selection.participant)
    if tonight.empty or signals is None:
        st.info("The minute-by-minute data for this night was not found.")
        return
    readings = local_night(signals, selection.night, tonight["bedtime"].iloc[0])
    if readings.empty:
        st.info("The minute-by-minute data for this night was not found.")
        return
    flags = selection.data.loc[selection.data["night_date"].eq(selection.night)]
    # A change in the sidebar reloads the whole page, so the replay waits for Play again.
    st.session_state[PLAYING] = None
    player(readings, flags, f"{selection.participant}_{selection.night}")
    st.caption(
        "Times are the person's local time. Readings arrive every 5 minutes; the replay moves 15 minutes at a time. "
        "Totals here are counted from the 5-minute readings, so they can differ slightly from the nightly summary."
    )
