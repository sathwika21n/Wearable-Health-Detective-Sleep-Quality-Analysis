"""Extra: how much the person's bedtime moves around from night to night."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from extras.nights import CLOCK_LABEL, clock, project_nights


TITLE = "Bedtime regularity"  # name in the Extras picker
ORDER = 6  # position in the picker


RECENT_NIGHTS = 14
MINIMUM_NIGHTS = 7
SERIES_COLOR = "#2a78d6"
SELECTED_COLOR = "#d55e00"
MIDDLE_COLOR = "#8a8984"


def minutes_off(bedtimes: np.ndarray) -> float:
    """Average distance, in minutes, from the middle bedtime, using only recorded bedtimes."""
    recorded = bedtimes[np.isfinite(bedtimes)]
    if len(recorded) < MINIMUM_NIGHTS:
        return float("nan")
    return float(np.mean(np.abs(recorded - np.median(recorded))) * 60)


def add_regularity(nights: pd.DataFrame) -> pd.DataFrame:
    """Add how much the bedtime moved around over the 14 nights ending at each night."""
    nights = nights.copy()
    nights["minutes_off"] = nights.groupby("participant_id")["bedtime"].transform(
        lambda bedtimes: bedtimes.rolling(RECENT_NIGHTS, min_periods=MINIMUM_NIGHTS).apply(minutes_off, raw=True)
    )
    return nights


regularity_table = st.cache_data(show_spinner=False)(add_regularity)


def compared_with_others(minutes: float, typical: pd.Series) -> str:
    """Where this falls among the typical levels of everyone in the study."""
    if minutes < typical.quantile(0.25):
        return "Your bedtime was more regular than most people's in this study."
    if minutes > typical.quantile(0.75):
        return "Your bedtime was less regular than most people's in this study."
    return "That is about as regular as most people in this study."


def compared_with_self(minutes: float, usual: float) -> str:
    if abs(minutes - usual) < 10:
        return "It is about the same as usual for you."
    return f"It is {'more' if minutes < usual else 'less'} regular than usual for you (about {usual:.0f} min)."


def bedtime_chart(rows: pd.DataFrame, night: str) -> alt.LayerChart:
    rows = rows.dropna(subset=["bedtime"])
    rows = rows.assign(night=pd.to_datetime(rows["night_date"]), bed_text=rows["bedtime"].map(clock))
    y = alt.Y(
        "bedtime:Q", title="Bedtime", scale=alt.Scale(zero=False),
        axis=alt.Axis(labelExpr=CLOCK_LABEL, tickMinStep=1),
    )
    x = alt.X("night:T", title=None, axis=alt.Axis(format="%b %d", tickCount=7))
    tooltip = [alt.Tooltip("night:T", title="Night", format="%b %d, %Y"), alt.Tooltip("bed_text:N", title="Bedtime")]
    middle = alt.Chart(pd.DataFrame({"bedtime": [rows["bedtime"].median()]})).mark_rule(
        color=MIDDLE_COLOR, strokeDash=[6, 4], strokeWidth=1.5,
    ).encode(y=y)
    dots = alt.Chart(rows).mark_circle(size=90, opacity=1, color=SERIES_COLOR).encode(x=x, y=y, tooltip=tooltip)
    selected = alt.Chart(rows.loc[rows["night_date"].eq(night)]).mark_point(
        shape="diamond", filled=True, size=200, opacity=1, color=SELECTED_COLOR, stroke="white", strokeWidth=1.5,
    ).encode(x=x, y=y, tooltip=tooltip)
    return alt.layer(middle, dots, selected).properties(height=260)


def show(selection) -> None:
    st.markdown("### Bedtime regularity")
    nights = project_nights(selection)
    if nights is None:
        return
    nights = regularity_table(nights)
    mine = nights.loc[nights["participant_id"].eq(selection.participant) & nights["night_date"].le(selection.night)]
    recent = mine.tail(RECENT_NIGHTS)
    if recent.empty or pd.isna(recent["minutes_off"].iloc[-1]):
        st.info("There are too few nights so far to say how regular your bedtime is.")
        return
    minutes = recent["minutes_off"].iloc[-1]
    typical = nights.groupby("participant_id")["minutes_off"].median().dropna()
    st.markdown(
        f"Over your last {int(recent['bedtime'].notna().sum())} recorded nights you usually went to bed around "
        f"**{clock(recent['bedtime'].median())}**, give or take **{minutes:.0f} minutes**."
    )
    sentences = [compared_with_others(minutes, typical)]
    earlier = mine["minutes_off"].iloc[:-RECENT_NIGHTS].dropna()
    if len(earlier) >= RECENT_NIGHTS:
        sentences.append(compared_with_self(minutes, earlier.median()))
    st.markdown(" ".join(sentences))
    st.altair_chart(bedtime_chart(recent, selection.night), use_container_width=True)
    st.caption(
        "Each dot is one night's bedtime. The dashed line is the middle bedtime, and the orange diamond is the "
        "selected night. Going to bed late can still be regular, if it is the same time every night."
    )
