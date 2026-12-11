"""Compare participant measurements on matching calendar nights."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


PEER_METRICS = {
    "total_sleep_min": "Total sleep",
    "deep_sleep_min": "Deep sleep",
    "rem_sleep_min": "REM sleep",
    "awake_min": "Awake time",
    "observed_awakenings_count": "Observed awakenings",
    "sleeping_hr_avg_bpm": "Sleeping heart rate",
    "hrv_rmssd_ms": "Heart rate variability",
}


def compare_peers(
    data: pd.DataFrame, participant: str, metric: str, start, end
) -> tuple[pd.DataFrame, int, str]:
    """Return dates with measurements for the participant and at least one peer."""
    rows = data.loc[data["metric"].eq(metric)].copy()
    rows["night_date"] = pd.to_datetime(rows["night_date"], errors="coerce")
    rows = rows.loc[rows["night_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if rows.duplicated(["participant_id", "night_date"]).any():
        raise ValueError("Duplicate participant-night metric rows in the selected baseline window.")
    rows["observed_value"] = pd.to_numeric(rows["observed_value"], errors="coerce")
    rows["observed_value"] = rows["observed_value"].replace([np.inf, -np.inf], np.nan)
    rows = rows.dropna(subset=["night_date", "observed_value"])
    units = rows["unit"].dropna().unique()
    if len(units) > 1:
        raise ValueError("This metric has inconsistent units across participants.")
    unit = str(units[0]) if len(units) else ""
    target = rows.loc[
        rows["participant_id"].eq(participant), ["night_date", "observed_value"]
    ].rename(columns={"observed_value": "participant_value"})
    peers = rows.loc[~rows["participant_id"].eq(participant)]
    peers = peers.loc[peers["night_date"].isin(target["night_date"])]
    daily = (
        peers.groupby("night_date")["observed_value"].agg(["mean", "count"])
        .rename(columns={"mean": "peer_mean", "count": "peer_count"})
        .reset_index()
    )
    trend = target.merge(daily, on="night_date", how="inner").sort_values("night_date")
    return trend, peers["participant_id"].nunique(), unit


def show_peer_comparison(data: pd.DataFrame, participant: str) -> None:
    st.markdown("### Compare with other participants")
    st.caption(
        "Compare your measurements with the average of other participants on the same dates. "
        "Participants are not matched by age or gender."
    )
    available = [metric for metric in PEER_METRICS if metric in set(data["metric"])]
    if not available:
        st.info("No supported measurements are available for comparison.")
        return
    metric = st.selectbox("Measurement to compare with peers", available, format_func=PEER_METRICS.get)
    target = data.loc[data["participant_id"].eq(participant)]
    dates = pd.to_datetime(target["night_date"], errors="coerce").dropna()
    if dates.empty:
        st.info("No valid dates are available for this participant.")
        return
    start, end = dates.min().date(), dates.max().date()
    date_range = st.date_input(
        "Participant comparison date range", value=(start, end), min_value=start, max_value=end,
    )
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        st.info("Select both a start and end date.")
        return
    try:
        trend, peer_count, unit = compare_peers(data, participant, metric, *date_range)
    except ValueError as exc:
        st.error(f"Cannot compare participants: {exc}")
        return
    if trend.empty:
        st.info("No matching dates have this measurement for both the selected participant and another participant.")
        return

    participant_mean = trend["participant_value"].mean()
    peer_mean = trend["peer_mean"].mean()
    difference = participant_mean - peer_mean
    comparison = (
        f"{abs(difference):.1f} {unit} {'higher' if difference > 0 else 'lower'}"
        if difference != 0 else "the same"
    )
    st.markdown(
        f"**Across {len(trend)} matching nights**, the participant averaged {participant_mean:.1f} {unit} "
        f"and the daily peer averages were {peer_mean:.1f} {unit}. "
        f"The participant's average was {comparison}."
    )
    st.caption(
        f"{peer_count} other {'participant' if peer_count == 1 else 'participants'} contributed. "
        "Each night has equal weight; "
        "the number of peers can vary by date."
    )

    chart_data = trend.melt(
        id_vars=["night_date", "peer_count"], value_vars=["participant_value", "peer_mean"],
        var_name="series", value_name="value",
    )
    chart_data["series"] = chart_data["series"].map({
        "participant_value": "Selected participant", "peer_mean": "Other participants' average",
    })
    chart = alt.Chart(chart_data).mark_circle(size=55, opacity=0.8).encode(
        x=alt.X("night_date:T", title="Night"),
        y=alt.Y("value:Q", title=f"{PEER_METRICS[metric]} ({unit})", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None),
        tooltip=[
            alt.Tooltip("night_date:T", title="Night", format="%b %d, %Y"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("value:Q", title="Value", format=".1f"),
            alt.Tooltip("peer_count:Q", title="Other participants"),
        ],
    ).properties(height=320)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Each pair of dots is one shared date. Missing measurements are excluded, "
        "and the participants contributing to the peer average may change over time. "
        "Temperature deviation is not compared because it is relative to each person's baseline. "
        "Differences are descriptive, not diagnoses or evidence of causation."
    )
