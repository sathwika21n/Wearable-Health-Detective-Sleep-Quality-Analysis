"""Extra: HRV and breathing rate against the person's own usual range.

Shown for information only. These are not part of the dashboard's flags or counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import altair as alt
import pandas as pd
import streamlit as st

from extras.nights import compare_with_recent, project_nights


TITLE = "HRV and breathing"  # name in the Extras picker
ORDER = 3  # position in the picker


RANGE_WIDTH = 2  # same width as the dashboard's usual range for the previous 7 nights
NIGHTS_SHOWN = 30
SERIES_COLOR = "#2a78d6"
SELECTED_COLOR = "#d55e00"


@dataclass(frozen=True)
class Vital:
    column: str
    label: str
    unit: str
    decimals: int
    meaning: str


VITALS = [
    Vital("hrv", "Heart rate variability (HRV)", "ms", 0,
          "How much the time between heartbeats varies. Everyone's level is different."),
    Vital("breathing", "Breathing rate", "breaths per minute", 1,
          "Average breaths per minute while asleep. It usually changes very little."),
]


def with_usual_range(nights: pd.DataFrame, column: str) -> pd.DataFrame:
    """One person's nights with the low and high end of their usual range."""
    compared = compare_with_recent(nights[column])
    # Enough earlier readings but no variation at all: the usual range is that one value.
    flat = compared["usual"].notna() & compared["spread"].isna()
    compared.loc[flat, "spread"] = 0.0
    compared["low"] = compared["usual"] - RANGE_WIDTH * compared["spread"]
    compared["high"] = compared["usual"] + RANGE_WIDTH * compared["spread"]
    compared["night_date"] = nights["night_date"]
    return compared


def range_sentence(value: float, low: float, high: float, decimals: int = 0) -> str:
    """Judge the rounded numbers, so the sentence always agrees with what is on screen."""
    if pd.isna(value):
        return "Not recorded this night."
    if pd.isna(low):
        return "Not enough earlier nights to compare yet."
    value, low, high = round(value, decimals), round(low, decimals), round(high, decimals)
    if value < low:
        return "Below your usual range."
    if value > high:
        return "Above your usual range."
    return "Within your usual range."


def vital_chart(rows: pd.DataFrame, night: str, vital: Vital) -> alt.LayerChart:
    rows = rows.assign(
        night=pd.to_datetime(rows["night_date"]),
        range_text=[
            "Not enough earlier nights" if pd.isna(low) else f"{low:.{vital.decimals}f} to {high:.{vital.decimals}f}"
            for low, high in zip(rows["low"], rows["high"])
        ],
    )
    title = f"{vital.label} ({vital.unit})"
    tooltip = [
        alt.Tooltip("night:T", title="Night", format="%b %d, %Y"),
        alt.Tooltip("value:Q", title=vital.label, format=f".{vital.decimals}f"),
        alt.Tooltip("range_text:N", title="Usual range"),
    ]
    base = alt.Chart(rows).encode(x=alt.X("night:T", title=None, axis=alt.Axis(format="%b %d", tickCount=6)))
    y = alt.Y("value:Q", title=title, scale=alt.Scale(zero=False))
    band = base.mark_area(color=SERIES_COLOR, opacity=0.18).encode(
        y=alt.Y("low:Q", title=title, scale=alt.Scale(zero=False)), y2="high:Q",
    )
    line = base.mark_line(color=SERIES_COLOR, strokeWidth=2).encode(y=y)
    points = base.mark_circle(color=SERIES_COLOR, size=64, opacity=1).encode(y=y, tooltip=tooltip)
    selected = alt.Chart(rows.loc[rows["night_date"].eq(night)]).mark_point(
        shape="diamond", filled=True, size=200, opacity=1, color=SELECTED_COLOR, stroke="white", strokeWidth=1.5,
    ).encode(x="night:T", y=y, tooltip=tooltip)
    return alt.layer(band, line, points, selected).properties(height=240)


def show(selection) -> None:
    st.markdown("### HRV and breathing rate")
    nights = project_nights(selection)
    if nights is None:
        return
    mine = nights.loc[nights["participant_id"].eq(selection.participant)]
    if not mine["night_date"].eq(selection.night).any():
        st.info("No HRV or breathing data was found for this night.")
        return
    for column, vital in zip(st.columns(2), VITALS):
        rows = with_usual_range(mine, vital.column)
        rows = rows.loc[rows["night_date"].le(selection.night)].tail(NIGHTS_SHOWN)
        tonight = rows.iloc[-1]
        with column, st.container(border=True):
            value = "—" if pd.isna(tonight["value"]) else f"{tonight['value']:.{vital.decimals}f} {vital.unit}"
            st.metric(vital.label, value)
            sentence = range_sentence(tonight["value"], tonight["low"], tonight["high"], vital.decimals)
            st.markdown(f"**{sentence}**")
            if pd.notna(tonight["low"]):
                st.markdown(
                    f"Usual range: {tonight['low']:.{vital.decimals}f} to {tonight['high']:.{vital.decimals}f}"
                )
            st.altair_chart(vital_chart(rows, selection.night, vital), use_container_width=True)
            st.caption(vital.meaning)
    st.caption(
        "The shaded band is your usual range, based on the 7 nights before each night. The orange diamond is the "
        "selected night. These two are shown for information and are not counted in the dashboard's flags."
    )
