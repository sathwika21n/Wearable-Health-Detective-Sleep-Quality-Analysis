"""Extra: when did the person's usual level move and stay moved for weeks?

Each measurement's nights are split where the average before and after differ most,
and the split is kept only if that difference is large compared with ordinary
night-to-night swings. Shuffling the nights into random order makes nearly all of
these shifts disappear, so they are not just noise.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from extras.nights import CLOCK_LABEL, project_nights, show_value


TITLE = "Shifts in what's normal"  # name in the Extras picker
ORDER = 8  # position in the picker


MINIMUM_STRETCH = 21  # nights on each side of a shift
MINIMUM_SIZE = 0.8  # size of a shift compared with ordinary night-to-night swings
SERIES_COLOR = "#2a78d6"
LEVEL_COLOR = "#d55e00"
MEASUREMENTS = {
    "heart_rate": ("Heart rate", "bpm"),
    "hrv": ("HRV", "ms"),
    "breathing": ("Breathing rate", "breaths/min"),
    "bedtime": ("Bedtime", "clock"),
    "total_sleep_min": ("Total sleep", "min"),
    "deep_sleep_min": ("Deep sleep", "min"),
}


def best_split(values: np.ndarray) -> tuple[int, float] | None:
    """Position where the averages before and after differ most, and how big that difference is."""
    count = len(values)
    if count < 2 * MINIMUM_STRETCH:
        return None
    before = np.arange(MINIMUM_STRETCH, count - MINIMUM_STRETCH + 1)
    after = count - before
    totals = np.cumsum(values)
    gap = (totals[-1] - totals[before - 1]) / after - totals[before - 1] / before
    position = int(np.argmax(gap**2 * before * after))
    split = int(before[position])
    within = np.concatenate([values[:split] - values[:split].mean(), values[split:] - values[split:].mean()])
    swing = np.sqrt((within**2).sum() / (count - 2))
    return (split, abs(gap[position]) / swing) if swing > 0 else (split, np.inf if gap[position] else 0.0)


def find_shifts(values: np.ndarray) -> list[int]:
    """Positions where a new lasting level starts."""
    found = best_split(values)
    if found is None or found[1] < MINIMUM_SIZE:
        return []
    split = found[0]
    return [*find_shifts(values[:split]), split, *(split + later for later in find_shifts(values[split:]))]


def with_levels(nights: pd.DataFrame, column: str) -> pd.DataFrame:
    """One person's recorded nights with the stretch each belongs to and that stretch's usual level."""
    rows = nights.dropna(subset=[column]).reset_index(drop=True)
    starts = find_shifts(rows[column].to_numpy())
    rows["stretch"] = np.searchsorted(starts, rows.index, side="right")
    rows["level"] = rows.groupby("stretch")[column].transform("mean")
    return rows


def describe_shifts(rows: pd.DataFrame, label: str, unit: str) -> list[str]:
    """One sentence per shift, oldest first."""
    stretches = rows.groupby("stretch").agg(start=("night_date", "first"), level=("level", "first"))
    sentences = []
    for (_, earlier), (_, later) in zip(stretches.iloc[:-1].iterrows(), stretches.iloc[1:].iterrows()):
        when = pd.Timestamp(later["start"]).strftime("%B %d, %Y")
        sentences.append(
            f"**{label}** went from about {show_value(earlier['level'], unit)} to about "
            f"{show_value(later['level'], unit)} around {when}."
        )
    return sentences


def level_chart(rows: pd.DataFrame, column: str, label: str, unit: str) -> alt.LayerChart:
    rows = rows.assign(
        night=pd.to_datetime(rows["night_date"]), value=rows[column],
        value_text=[show_value(value, unit) for value in rows[column]],
        level_text=[show_value(value, unit) for value in rows["level"]],
    )
    axis = alt.Axis(labelExpr=CLOCK_LABEL, tickMinStep=1) if unit == "clock" else alt.Axis()
    title = label if unit == "clock" else f"{label} ({unit})"
    x = alt.X("night:T", title=None, axis=alt.Axis(format="%b %Y", tickCount=8))
    dots = alt.Chart(rows).mark_circle(size=50, opacity=0.4, color=SERIES_COLOR).encode(
        x=x, y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False), axis=axis),
        tooltip=[
            alt.Tooltip("night:T", title="Night", format="%b %d, %Y"),
            alt.Tooltip("value_text:N", title=label),
            alt.Tooltip("level_text:N", title="Usual then"),
        ],
    )
    levels = alt.Chart(rows).mark_line(color=LEVEL_COLOR, strokeWidth=3).encode(
        x=x, y=alt.Y("level:Q", title=title), detail="stretch:N",
    )
    return alt.layer(dots, levels).properties(height=280)


def shift_summary(nights: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Measurements that shifted, that were checked and stayed level, and that had too few readings."""
    moved, steady, missing = [], [], []
    for column in MEASUREMENTS:
        if nights[column].notna().sum() < 2 * MINIMUM_STRETCH:
            missing.append(column)
        elif with_levels(nights, column)["stretch"].max() > 0:
            moved.append(column)
        else:
            steady.append(column)
    return moved, steady, missing


def show(selection) -> None:
    st.markdown("### Shifts in what's normal")
    nights = project_nights(selection)
    if nights is None:
        return
    mine = nights.loc[nights["participant_id"].eq(selection.participant)]
    if len(mine) < 2 * MINIMUM_STRETCH:
        st.info(f"This needs at least {2 * MINIMUM_STRETCH} recorded nights, and there are {len(mine)}.")
        return
    moved, steady, missing = shift_summary(mine)
    if missing:
        st.caption(f"Not enough readings to check: {', '.join(MEASUREMENTS[column][0] for column in missing)}.")
    if not moved and not steady:
        st.info("There are not enough readings of any measurement to look for lasting shifts.")
        return
    leveled = {column: with_levels(mine, column) for column in [*moved, *steady]}
    steady = [MEASUREMENTS[column][0] for column in steady]
    if moved:
        st.markdown("Your usual level moved and stayed there for at least three weeks:")
        st.markdown("\n".join(
            f"- {sentence}" for column in moved for sentence in describe_shifts(leveled[column], *MEASUREMENTS[column])
        ))
        if steady:
            st.markdown(f"No lasting shift in: {', '.join(steady)}.")
    else:
        st.markdown("**No lasting shifts found.** Your usual levels stayed about the same over your whole record.")

    column = st.selectbox(
        "Measurement to show", list(leveled),
        format_func=lambda name: MEASUREMENTS[name][0], key=f"extras_shift_{selection.participant}",
    )
    st.altair_chart(level_chart(leveled[column], column, *MEASUREMENTS[column]), use_container_width=True)
    st.caption(
        "Each dot is one night. The orange line is the usual level in each stretch of time. This looks at the whole "
        "record, not only the selected night. It shows when a level moved, not why."
    )
