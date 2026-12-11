"""Extra: the person's earlier nights that were most like the selected one."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from extras.nights import project_nights, show_value


TITLE = "Similar nights"  # name in the Extras picker
ORDER = 5  # position in the picker


MATCHES = 3
MINIMUM_EARLIER_NIGHTS = 14
# Two random nights of the same person are usually about 1 apart.
VERY_ALIKE, SOMEWHAT_ALIKE = 0.6, 1.0
COMPARED = {
    "bedtime": ("Bedtime", "clock"),
    "total_sleep_min": ("Total sleep", "min"),
    "deep_sleep_min": ("Deep sleep", "min"),
    "rem_sleep_min": ("REM sleep", "min"),
    "awake_min": ("Awake time", "min"),
    "heart_rate": ("Heart rate", "bpm"),
    "temperature": ("Temperature deviation", "°C"),
}


def similar_nights(nights: pd.DataFrame, night: str, matches: int = MATCHES) -> pd.DataFrame:
    """Earlier nights of one person, most alike first, with how far apart they are.

    Each measurement counts equally: differences are divided by how much that
    measurement normally varies for this person, then averaged.
    """
    columns = list(COMPARED)
    complete = nights.dropna(subset=columns)
    tonight = complete.loc[complete["night_date"].eq(night), columns]
    earlier = complete.loc[complete["night_date"].lt(night)]
    if tonight.empty or len(earlier) < MINIMUM_EARLIER_NIGHTS:
        return earlier.iloc[:0].assign(apart=pd.Series(dtype=float))
    spread = earlier[columns].std()
    varying = spread.index[spread.gt(0)]
    if varying.empty:  # every earlier night is the same, so there is no scale to compare on
        return earlier.iloc[:0].assign(apart=pd.Series(dtype=float))
    apart = ((earlier[varying] - tonight.iloc[0][varying]) / spread[varying]).abs().mean(axis=1)
    found = earlier.assign(apart=apart)
    return found.loc[found["apart"].notna()].nsmallest(matches, "apart")


def likeness(apart: float) -> str:
    if apart < VERY_ALIKE:
        return "Very alike"
    return "Somewhat alike" if apart < SOMEWHAT_ALIKE else "Not much alike"


def comparison_table(tonight: pd.Series, found: pd.DataFrame) -> pd.DataFrame:
    """Measurements down the side, the selected night first, then its matches."""
    table = {"Measurement": [label for label, _ in COMPARED.values()]}
    table["Selected night"] = [show_value(tonight[column], unit) for column, (_, unit) in COMPARED.items()]
    for _, row in found.iterrows():
        name = pd.Timestamp(row["night_date"]).strftime("%b %d, %Y")
        table[name] = [show_value(row[column], unit) for column, (_, unit) in COMPARED.items()]
    return pd.DataFrame(table)


def show(selection) -> None:
    st.markdown("### Similar nights")
    nights = project_nights(selection)
    if nights is None:
        return
    mine = nights.loc[nights["participant_id"].eq(selection.participant)]
    found = similar_nights(mine, selection.night)
    if found.empty:
        st.info(
            "No match can be found: there are too few earlier nights, a measurement is missing, "
            "or the earlier nights don't vary enough to compare."
        )
        return
    best = found.iloc[0]
    best_date = pd.Timestamp(best["night_date"]).strftime("%B %d, %Y")
    if best["apart"] < SOMEWHAT_ALIKE:
        st.markdown(f"Of your earlier nights, **{best_date}** was the most like this one.")
    else:
        st.markdown(f"**This was an unusual night.** Even the closest earlier night, {best_date}, was quite different.")
    tonight = mine.loc[mine["night_date"].eq(selection.night)].iloc[0]
    st.dataframe(comparison_table(tonight, found), hide_index=True, use_container_width=True)
    matches = " · ".join(
        f"{pd.Timestamp(row['night_date']).strftime('%b %d, %Y')}: {likeness(row['apart']).lower()}"
        for _, row in found.iterrows()
    )
    st.markdown(f"**How close are they?** {matches}")
    st.caption(
        "Nights are matched on all the measurements in the table, each counting equally and judged by how much "
        "it normally varies for you. Only nights before the selected one are searched."
    )
