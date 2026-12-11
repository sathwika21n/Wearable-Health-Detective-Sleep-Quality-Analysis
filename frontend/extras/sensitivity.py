"""Extra: try stricter or looser flags on screen. Saved results are never changed."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from insights import format_amount


TITLE = "Sensitivity slider"  # name in the Extras picker
ORDER = 7  # position in the picker


STANDARD = "Standard"
# Name -> how many times the standard limit a change has to reach.
SETTINGS = {
    "Only very big changes": 1.5,
    "Fewer flags": 1.25,
    STANDARD: 1.0,
    "More flags": 0.75,
    "Many more flags": 0.5,
}


def numbers(rows: pd.DataFrame, column: str) -> pd.Series:
    if column not in rows:
        return pd.Series(float("nan"), index=rows.index)
    return pd.to_numeric(rows[column], errors="coerce")


def flagged_at(rows: pd.DataFrame, times_limit: float) -> pd.Series:
    """Which rows would be flagged if the limit were this many times the standard one."""
    saved = rows["status"].eq("change")
    if times_limit == 1:
        return saved
    kind = rows["threshold_type"] if "threshold_type" in rows else pd.Series("", index=rows.index)
    size = numbers(rows, "difference").where(kind.eq("absolute_difference"))
    size = size.fillna(numbers(rows, "z_score").where(kind.eq("absolute_z_score"))).abs()
    limit = numbers(rows, "threshold_value") * times_limit
    compared = rows["status"].isin({"normal", "change"})
    # Rows without the numbers behind their flag keep the saved answer.
    return (compared & size.ge(limit)).where(size.notna() & limit.notna(), saved)


def night_table(rows: pd.DataFrame, flagged: pd.Series) -> pd.DataFrame:
    """The selected night's comparable measurements, flagged ones first."""
    labels = rows["metric"].str.replace("_", " ").str.capitalize()
    if "metric_label" in rows:
        labels = rows["metric_label"].fillna(labels)
    table = pd.DataFrame({
        "Measurement": labels,
        "This night": [format_amount(v, u) for v, u in zip(rows["observed_value"], rows["unit"])],
        "Usual": [format_amount(v, u) for v, u in zip(rows["baseline_value"], rows["unit"])],
        "Standard": rows["status"].eq("change").map({True: "⚠️ Flagged", False: "Not flagged"}),
        "With your setting": flagged.map({True: "⚠️ Flagged", False: "Not flagged"}),
        "_order": ~flagged,
    })
    return table.sort_values("_order", kind="stable").drop(columns="_order")


def show(selection) -> None:
    st.markdown("### How sensitive should the flags be?")
    setting = st.select_slider(
        "Left flags only big changes. Right flags small changes too.", list(SETTINGS), value=STANDARD,
        key="extras_sensitivity",
    )
    rows = selection.data
    compared = rows.loc[rows["status"].isin({"normal", "change"}) & rows["baseline_value"].notna()]
    tonight = compared.loc[compared["night_date"].eq(selection.night)]
    if tonight.empty:
        st.info("This night has nothing to compare yet, so there is nothing to flag.")
        return
    flagged = flagged_at(compared, SETTINGS[setting])
    standard = compared["status"].eq("change")
    nights = compared["night_date"].nunique()

    columns = st.columns(2)
    for column, name, now, before in (
        (columns[0], "Flags on this night", flagged[tonight.index].sum(), standard[tonight.index].sum()),
        (columns[1], "Average flags per night", flagged.sum() / nights, standard.sum() / nights),
    ):
        as_text = "{:.0f}" if column is columns[0] else "{:.1f}"
        column.metric(name, as_text.format(now))
        column.caption(f"Standard setting: {as_text.format(before)}")
    st.dataframe(night_table(tonight, flagged[tonight.index]), hide_index=True, use_container_width=True)
    st.caption(
        "More flags means smaller changes are noticed, but also more ordinary nights get flagged. "
        "This is only a preview: the rest of the dashboard and the saved results keep the standard setting."
    )
