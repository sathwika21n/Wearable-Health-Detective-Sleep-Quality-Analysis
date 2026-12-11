"""Extra: nights where four body signals all moved the same unusual way together.

The data has no record of how anyone felt, so this never says why it happened.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from extras.nights import compare_with_recent, project_nights
from insights import format_amount


TITLE = "Body strain"  # name in the Extras picker
ORDER = 4  # position in the picker


LIMIT = 1  # how far past the usual level each signal has to be, in usual night-to-night swings
# Column -> (name, unit, decimals, direction that counts)
SIGNALS = {
    "heart_rate": ("Heart rate", "bpm", 0, 1),
    "temperature": ("Temperature deviation", "°C", 2, 1),
    "breathing": ("Breathing rate", "/min", 1, 1),
    "hrv": ("HRV", "ms", 0, -1),
}


def add_strain(nights: pd.DataFrame) -> pd.DataFrame:
    """Add each signal's usual level, whether it moved, and whether all four did."""
    nights = nights.copy()
    moved = []
    for column, (_, _, _, direction) in SIGNALS.items():
        groups = nights.groupby("participant_id")[column]
        steps = groups.transform(lambda values: compare_with_recent(values)["steps"])
        nights[f"{column}_usual"] = groups.transform(lambda values: compare_with_recent(values)["usual"])
        nights[f"{column}_moved"] = (steps * direction).ge(LIMIT)
        moved.append(f"{column}_moved")
        nights[f"{column}_known"] = steps.notna()
    nights["signals_moved"] = nights[moved].sum(axis=1)
    nights["comparable"] = nights[[f"{column}_known" for column in SIGNALS]].all(axis=1)
    nights["strain"] = nights["comparable"] & nights[moved].all(axis=1)
    return nights


checked_nights = st.cache_data(show_spinner=False)(add_strain)


def expected_by_chance(nights: pd.DataFrame) -> float:
    """Nights we would expect if the four signals had nothing to do with each other."""
    comparable = nights.loc[nights["comparable"]]
    expected = float(len(comparable))
    for column in SIGNALS:
        expected *= comparable[f"{column}_moved"].mean()
    return expected


def signal_sentence(row: pd.Series, column: str) -> str:
    """Which way the signal moved, and whether that was far enough to count toward the alert."""
    direction = SIGNALS[column][3]
    word = "higher" if direction > 0 else "lower"
    if row[f"{column}_moved"]:
        return f"**{word.capitalize()} than usual**, enough to count"
    if (row[column] - row[f"{column}_usual"]) * direction > 0:
        return f"A little {word} than usual, not enough to count"
    return f"Not {word} than usual"


def show_signal(row: pd.Series, column: str) -> None:
    name, unit, decimals, direction = SIGNALS[column]
    if column == "temperature":
        value, usual = format_amount(row[column], unit), format_amount(row[f"{column}_usual"], unit)
    else:
        value, usual = f"{row[column]:.{decimals}f} {unit}", f"{row[f'{column}_usual']:.{decimals}f} {unit}"
    st.metric(name, value)
    st.markdown(signal_sentence(row, column))
    st.caption(f"Usual lately: {usual}")


def show(selection) -> None:
    st.markdown("### Body strain")
    st.markdown(
        "This looks for nights when four signals move together: heart rate, temperature and breathing rate "
        "are all up, and HRV (how much the time between heartbeats varies) is down."
    )
    nights = project_nights(selection)
    if nights is None:
        return
    nights = checked_nights(nights)
    mine = nights.loc[nights["participant_id"].eq(selection.participant)]
    tonight = mine.loc[mine["night_date"].eq(selection.night) & mine["comparable"]]

    if tonight.empty:
        st.info("This night cannot be checked: a measurement is missing or there are too few earlier nights.")
    else:
        row = tonight.iloc[0]
        if row["strain"]:
            st.warning("**All four signals moved together this night.**", icon="⚠️")
        else:
            st.success(f"No alert: {row['signals_moved']} of the 4 signals moved this way.", icon="✅")
        for column, signal in zip(st.columns(4), SIGNALS):
            with column, st.container(border=True):
                show_signal(row, signal)

    flagged = mine.loc[mine["strain"], "night_date"]
    if flagged.empty:
        st.markdown("None of your recorded nights had all four signals move together.")
    else:
        dates = " · ".join(pd.to_datetime(flagged).dt.strftime("%b %d, %Y"))
        st.markdown(f"**Your nights with this alert ({len(flagged)}):** {dates}")
    st.caption(
        f"Across everyone, this happened on {int(nights['strain'].sum())} of {int(nights['comparable'].sum()):,} nights. "
        f"If the four signals were unrelated, we would expect about {expected_by_chance(nights):.0f}. "
        "Heart rate and HRV often move together, so some overlap is normal. The data does not say why "
        "a night looks like this, and this is not a health check or medical advice."
    )
