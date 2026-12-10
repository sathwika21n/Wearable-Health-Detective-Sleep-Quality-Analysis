"""Explain estimated sleep stages and compare consecutive recorded nights."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from insights import NightSummary


STAGES = (
    ("Awake", "awake_min", "Time awake during the sleep window; brief awakenings can occur between cycles."),
    ("Light", "light_sleep_min", "Lighter non-REM sleep includes the transition into sleep and established sleep."),
    ("Deep", "deep_sleep_min", "Deep non-REM sleep is slow-wave sleep, usually more common early in the night."),
    ("REM", "rem_sleep_min", "Rapid eye movement sleep is a phase with active brain activity and frequent dreaming."),
)
MEASUREMENTS = STAGES + (
    ("Total sleep", "total_sleep_min", "Total time asleep, excluding awake time; not a separate stage."),
)


def stage_comparison(data: pd.DataFrame, night: str) -> tuple[pd.DataFrame, str | None]:
    """Compare the selected night to the preceding recorded night, not the preceding valid value."""
    dates = sorted(data.loc[data["night_date"].lt(night), "night_date"].dropna().unique())
    previous = dates[-1] if dates else None
    rows = data.loc[
        data["night_date"].isin([date for date in (night, previous) if date is not None])
        & data["metric"].isin([metric for _, metric, _ in MEASUREMENTS])
    ]
    if rows.duplicated(["night_date", "metric"]).any():
        raise ValueError("Duplicate stage measurements for a night in the selected baseline window.")

    def value(date: str | None, metric: str) -> float | None:
        row = rows.loc[rows["night_date"].eq(date) & rows["metric"].eq(metric)]
        if row.empty:
            return None
        if row.iloc[0]["unit"] != "min":
            raise ValueError("Sleep duration measurements must be in minutes.")
        number = pd.to_numeric(row.iloc[0]["observed_value"], errors="coerce")
        return float(number) if pd.notna(number) and math.isfinite(number) and number >= 0 else None

    result = []
    for label, metric, description in MEASUREMENTS:
        current = value(night, metric)
        prior = value(previous, metric)
        if current is None or prior is None:
            difference = "Not available"
        elif current == prior:
            difference = "Same"
        else:
            direction = "more" if current > prior else "less"
            difference = f"{abs(current - prior):g} min {direction}"
        result.append({
            "Stage": label,
            "What it means": description,
            "Selected night": f"{current:g} min" if current is not None else "Not recorded",
            "Previous recorded night": f"{prior:g} min" if prior is not None else "Not recorded",
            "Difference": difference,
        })
    return pd.DataFrame(result), previous


def show_sleep_stages(
    data: pd.DataFrame, night: str, use_ai: bool, summary: NightSummary, insight_source: str
) -> None:
    st.markdown("### Understanding your sleep stages")
    try:
        stages, previous = stage_comparison(data, night)
    except ValueError as exc:
        st.error(f"Cannot compare sleep stages: {exc}")
        return
    if previous:
        st.caption(
            f"Comparing {night} with the previous recorded night, {previous}. "
            "That night may not be the previous calendar day."
        )
    else:
        st.caption("There is no earlier recorded night to compare.")
    st.dataframe(stages, hide_index=True, use_container_width=True)
    st.caption(
        "Awake is not a sleep stage. These are wearable estimates, not clinical measurements. "
        "Time in each stage varies by age and from night to night; there is no single "
        "recommended duration for each stage. The previous night is a comparison, not a target."
    )
    st.markdown(
        "For adults, a general recommendation is **at least 7 hours of total sleep regularly**; "
        "sleep needs vary with age. "
        "[Sleep stages (NIH)](https://www.nhlbi.nih.gov/health/sleep/stages-of-sleep) · "
        "[Adult sleep recommendation (AASM)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4434546/) · "
        "[Wearable limitations (AASM)](https://aasm.org/advocacy/position-statements/consumer-sleep-technology/)"
    )
    if use_ai:
        st.markdown("### AI-assisted highlights for this night")
        if insight_source != "AI-generated":
            st.info("AI feedback is unavailable for this night. The measurements and comparisons above are still available.")
        elif not summary.timeline_details:
            st.info("AI did not select a sleep or heart-rate highlight for this night. See Overview for its other feedback.")
        else:
            for sentence in summary.timeline_details:
                st.markdown(f"- {sentence}")
            st.caption(
                "AI selected these checked observations and any general habit ideas for this night. "
                "Habit ideas do not guarantee changes in a particular sleep stage. "
                "These are not diagnoses or medical advice."
            )
