"""Extra: was this a late night for this person, and what usually goes with that?"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from extras.nights import clock, project_nights
from insights import format_amount


TITLE = "Late bedtimes"  # name in the Extras picker
ORDER = 2  # position in the picker


USUAL_NIGHTS = 30  # a person's usual bedtime is the middle value of this many earlier nights
MINIMUM_USUAL_NIGHTS = 7
LATE_HOURS = 1.5
CLOSE_HOURS = 1.0
MINIMUM_PER_GROUP = 5
SERIES_COLOR = "#2a78d6"
SELECTED_COLOR = "#d55e00"


def add_lateness(nights: pd.DataFrame) -> pd.DataFrame:
    """Add each person's usual bedtime and how many hours later than that they went to bed."""
    nights = nights.copy()
    nights["usual_bedtime"] = nights.groupby("participant_id")["bedtime"].transform(
        lambda bedtimes: bedtimes.shift().rolling(USUAL_NIGHTS, min_periods=MINIMUM_USUAL_NIGHTS).median()
    )
    nights["hours_later"] = nights["bedtime"] - nights["usual_bedtime"]
    return nights


def sleep_after_late_nights(nights: pd.DataFrame) -> pd.DataFrame:
    """Per person: average sleep on late nights and on nights close to their usual bedtime.

    Only nights with a total-sleep reading count toward each group's minimum.
    """
    nights = nights.dropna(subset=["total_sleep_min"])
    late = nights.loc[nights["hours_later"].ge(LATE_HOURS)].groupby("participant_id")["total_sleep_min"]
    close = nights.loc[nights["hours_later"].abs().lt(CLOSE_HOURS)].groupby("participant_id")["total_sleep_min"]
    result = pd.DataFrame({
        "late_nights": late.size(), "late_sleep": late.mean(),
        "close_nights": close.size(), "close_sleep": close.mean(),
    })
    result = result.loc[
        result["late_nights"].ge(MINIMUM_PER_GROUP) & result["close_nights"].ge(MINIMUM_PER_GROUP)
    ].copy()
    result["difference"] = result["late_sleep"] - result["close_sleep"]
    return result


def bedtime_sentence(hours_later: float, bedtime: float, usual: float) -> str:
    if hours_later >= LATE_HOURS:
        how = f"{format_amount(hours_later * 60, 'min')} later than usual for you"
    elif hours_later <= -LATE_HOURS:
        how = f"{format_amount(-hours_later * 60, 'min')} earlier than usual for you"
    else:
        how = "close to your usual bedtime"
    return f"You went to bed at {clock(bedtime)}, {how} (about {clock(usual)} lately)."


def more_or_less(minutes: float) -> str:
    return f"{format_amount(abs(minutes), 'min')} {'less' if minutes < 0 else 'more'}"


def lateness_chart(nights: pd.DataFrame, night: str) -> alt.LayerChart:
    rows = nights.dropna(subset=["hours_later", "total_sleep_min"]).copy()
    rows["sleep_hours"] = rows["total_sleep_min"] / 60
    rows["night_text"] = pd.to_datetime(rows["night_date"]).dt.strftime("%b %d, %Y")
    rows["bed_text"] = rows["bedtime"].map(clock)
    rows["sleep_text"] = rows["total_sleep_min"].map(lambda minutes: format_amount(minutes, "min"))
    base = alt.Chart(rows).encode(
        x=alt.X(
            "hours_later:Q", title="Hours later than usual bedtime (negative = earlier)",
            axis=alt.Axis(format="d", tickMinStep=1),
        ),
        y=alt.Y("sleep_hours:Q", title="Hours slept", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("night_text:N", title="Night"),
            alt.Tooltip("bed_text:N", title="Bedtime"),
            alt.Tooltip("sleep_text:N", title="Slept"),
        ],
    )
    dots = base.mark_circle(size=64, opacity=0.5, color=SERIES_COLOR)
    selected = base.transform_filter(alt.datum.night_date == night).mark_point(
        shape="diamond", filled=True, size=200, opacity=1, color=SELECTED_COLOR, stroke="white", strokeWidth=1.5,
    )
    return alt.layer(dots, selected).properties(height=280)


def show(selection) -> None:
    st.markdown("### Late bedtimes")
    nights = project_nights(selection)
    if nights is None:
        return
    nights = add_lateness(nights)
    mine = nights.loc[nights["participant_id"].eq(selection.participant)]
    tonight = mine.loc[mine["night_date"].eq(selection.night)].dropna(subset=["hours_later"])
    averages = sleep_after_late_nights(nights)

    if tonight.empty:
        st.info("There are not enough earlier nights to know the usual bedtime for this night.")
    else:
        row = tonight.iloc[0]
        sentence = bedtime_sentence(row["hours_later"], row["bedtime"], row["usual_bedtime"])
        if row["hours_later"] >= LATE_HOURS:
            st.warning(f"**Late night.** {sentence}", icon="🌙")
        else:
            st.markdown(f"**{sentence}**")

    if selection.participant in averages.index:
        own = averages.loc[selection.participant]
        st.markdown(
            f"On your {int(own['late_nights'])} late nights you slept about **{more_or_less(own['difference'])}** "
            f"than on nights close to your usual bedtime "
            f"({format_amount(own['late_sleep'], 'min')} compared with {format_amount(own['close_sleep'], 'min')})."
        )
    else:
        st.markdown("You have too few late nights to say what usually goes with them for you.")
    if not averages.empty:
        shorter = int(averages["difference"].lt(0).sum())
        st.markdown(
            f"Across everyone in the study, {shorter} of the {len(averages)} people with enough late nights slept less "
            f"on them, by about {format_amount(abs(averages['difference'].mean()), 'min')} on average."
        )
    if mine["hours_later"].notna().any():
        st.altair_chart(lateness_chart(mine, selection.night), use_container_width=True)
        diamond = "The orange diamond is the selected night. " if not tonight.empty else ""
    else:
        diamond = ""
    st.caption(
        f"{diamond}A late night means going to bed at least 1.5 hours later than your usual time over the "
        "previous 30 nights. Late nights and shorter sleep tend to come together; "
        "this does not show that one causes the other."
    )
