"""Streamlit sleep dashboard backed by a documented long-format CSV."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ai_insights import get_summary
from charts import LOCAL_TIMEZONE, show_metric_comparison, show_night_timeline, show_temperature_trend
from data_loader import (
    APPLE_SOURCE, GENERATED_PATH, OURA_SOURCE, apple_output_directory,
    load_apple_nightly_features, load_dashboard_data, results_outdated,
)
from extras import extra_tab_names, show_extras
from history import show_history
from insights import DISCLAIMER, Fact, compared_with_usual, format_amount, night_facts, night_rarity
from peer_comparison import show_peer_comparison
from report import build_participant_report, report_filename
from sleep_stages import show_sleep_stages


METRIC_LABELS = {
    "total_sleep_min": "Total sleep",
    "deep_sleep_min": "Deep sleep",
    "rem_sleep_min": "REM sleep",
    "light_sleep_min": "Light sleep",
    "awake_min": "Awake time",
    "observed_awakenings_count": "Observed awakenings",
    "sleeping_hr_avg_bpm": "Sleeping heart rate",
    "hrv_rmssd_ms": "Heart rate variability (RMSSD)",
    "temperature_delta_c": "Temperature deviation",
}
STATUS_BADGES = {
    "change": ":orange-background[Changed]",
    "normal": ":green-background[Usual]",
    "missing": ":gray-background[No data]",
    "insufficient_history": ":gray-background[Too early to tell]",
}
RARITY_COLORS = {"usual": "green", "uncommon": "blue", "unusual": "orange"}
# Shown on the Overview for every night, whether or not they changed.
GLANCE_METRICS = ["total_sleep_min", "deep_sleep_min", "sleeping_hr_avg_bpm", "temperature_delta_c"]
WINDOW_LABELS = {
    "1_day": "Previous night",
    "7_days": "Previous 7 nights",
    "14_days": "Previous 14 nights",
    "30_days": "Previous 30 nights",
}


def format_value(value, unit: str) -> str:
    if pd.isna(value):
        return "—"
    number = float(value)
    shown = f"{number:.1f}" if number % 1 else f"{number:.0f}"
    return f"{shown} {unit}".strip()


def show_metric_card(fact: Fact) -> None:
    with st.container(border=True):
        st.markdown(f"**{fact.label}**  \n{STATUS_BADGES.get(fact.status, '')}")
        value = "—" if fact.observed is None else format_amount(fact.observed, fact.unit)
        st.metric(fact.label, value, label_visibility="collapsed")
        st.caption(compared_with_usual(fact))


def show_metric_cards(facts: list[Fact]) -> None:
    for start in range(0, len(facts), 4):
        for card, fact in zip(st.columns(4), facts[start:start + 4]):
            with card:
                show_metric_card(fact)


st.set_page_config(page_title="Sleep Detective Dashboard", page_icon="🌙", layout="wide")
st.title("🌙 Sleep Detective Dashboard")
st.markdown(
    "See how one night's sleep compares with the same person's own recent nights. "
    "A **change** means a measurement met the comparison rule. "
    "Changes are patterns in the data, not medical advice."
)

# Filled in below, but shown first because it is what people change most.
night_choices = st.sidebar.container()

with st.sidebar:
    source = st.selectbox("Data source", [OURA_SOURCE, APPLE_SOURCE])
    is_apple = source == APPLE_SOURCE
    apple_dir = apple_output_directory() if is_apple else None
    uploaded = None
    if not is_apple:
        uploaded = st.file_uploader("Upload dashboard CSV", type=["csv"])
        if uploaded is not None:
            st.caption("Using uploaded CSV.")
        elif GENERATED_PATH.exists():
            st.caption("Using the project's sleep data.")
        else:
            st.caption("Generated results not found; using documented sample data.")

    st.divider()
    st.header("Insights")
    use_ai = st.toggle(
        "Use AI-generated insights",
        value=False,
        key=f"ai_insights_{source}",
        help=(
            "Sends the selected night's summary measurements to the configured AI provider."
            if is_apple else
            "Uses AI when an API key is available. "
            "The selected night's measurements and recent values are sent to the configured AI provider. "
            "If AI is unavailable or fails, the dashboard uses the standard summary."
        ),
    )

try:
    data, source_name = load_dashboard_data(uploaded, data_source=source, apple_output_dir=apple_dir)
except (OSError, pd.errors.ParserError, ValueError) as exc:
    if is_apple:
        st.error("Could not read the Apple Health change-detection CSV. Check the setup in the README.")
    else:
        st.error(f"Could not load dashboard data: {exc}")
    st.stop()

if data.empty:
    if is_apple:
        st.info("Apple Health results are unavailable. Generate the Apple results and set APPLE_HEALTH_OUTPUT_DIR.")
    else:
        st.warning("No dashboard records are available in this file.")
    st.stop()

if not is_apple and uploaded is None and not GENERATED_PATH.exists():
    st.warning(
        "This is sample data, because the real results haven't been built yet. "
        "To build them, run `python run.py` in the project folder."
    )
elif not is_apple and uploaded is None and results_outdated():
    st.warning(
        "These results are older than the data they come from. "
        "To update them, run `python run.py` in the project folder."
    )

with st.sidebar:
    st.caption(f"Source: `{source_name}` · {len(data):,} metric records")

with night_choices:
    st.header("Choose a night")
    participants = sorted(data["participant_id"].unique())
    participant = st.selectbox("Participant", participants)

participant_data = data.loc[data["participant_id"].eq(participant)]
apple_nights = None
if apple_dir is not None:
    try:
        apple_features = load_apple_nightly_features(apple_dir)
        apple_nights = apple_features.loc[apple_features["participant_id"].eq(participant)]
    except (OSError, ValueError):
        st.warning("Apple nightly features could not be loaded. The change-detection results are still available.")
windows = sorted(participant_data["baseline_window"].dropna().astype(str).unique())
if not windows:
    st.warning("No baseline-window values are available for this participant.")
    st.stop()
default_window = next((value for value in windows if value == "7_days"), windows[0])
with night_choices:
    baseline_window = st.selectbox(
        "Compare with",
        windows,
        index=windows.index(default_window),
        format_func=lambda value: WINDOW_LABELS.get(value, value.replace("_", " ").title()),
        help="Choose how many previously recorded nights to use for comparison.",
    )
participant_data = participant_data.loc[participant_data["baseline_window"].astype(str).eq(baseline_window)]
dates = sorted(participant_data["night_date"].dropna().unique(), reverse=True)
if not dates:
    st.warning("No valid night dates are available for this participant.")
    st.stop()

range_start = pd.Timestamp(min(dates)).date()
range_end = pd.Timestamp(max(dates)).date()
with st.sidebar:
    st.divider()
    st.header("Report")
    report_range = st.date_input(
        "PDF report date range",
        value=(range_start, range_end),
        min_value=range_start,
        max_value=range_end,
        help="Choose the nights included in the shareable participant summary.",
    )
if isinstance(report_range, tuple) and len(report_range) == 2:
    report_start, report_end = report_range
else:
    report_start = report_end = report_range

with night_choices:
    night = st.selectbox("Night", dates, format_func=lambda value: pd.Timestamp(value).strftime("%b %d, %Y"))

selected = participant_data.loc[participant_data["night_date"].eq(night)].copy()
if selected["metric"].duplicated(keep=False).any():
    st.error("This participant-night has duplicate metric rows. Keep one row per metric in the input.")
    st.stop()


def build_report() -> bytes:
    return build_participant_report(
        participant_data, participant, baseline_window, report_start, report_end, METRIC_LABELS,
    )


with st.sidebar:
    if participant_data["night_date"].between(str(report_start), str(report_end)).any():
        # Passing the function means the PDF, which takes a few seconds, is only built when asked for.
        st.download_button(
            "Download participant report (PDF)",
            data=build_report,
            file_name=report_filename(participant, report_start, report_end),
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.warning("PDF report unavailable: there are no nights in the selected date range.")

st.subheader(f"Participant {participant} · Night of {pd.Timestamp(night).strftime('%B %d, %Y')}")

changes = selected.loc[selected["status"].eq("change")]
(
    overview_tab, metrics_tab, history_tab, timeline_tab,
    temperature_tab, comparison_tab, peers_tab, *extra_tabs,
) = st.tabs([
    "Overview", "Metric details", "History", "Night timeline", "Temperature trend",
    "Compare metrics", "Compare participants", *extra_tab_names(),
])

with overview_tab:
    facts = night_facts(selected, METRIC_LABELS)
    night_summary, insight_source = get_summary(
        facts, use_ai=use_ai, history=participant_data, night=night
    )
    with st.container(border=True):
        st.markdown("### What stood out")
        rarity = night_rarity(participant_data, night)
        if rarity is not None:
            st.markdown(f":{RARITY_COLORS[rarity.level]}-background[**{rarity.title}**] {rarity.detail}")
        st.markdown(f"**{night_summary.headline}**")
        for sentence in night_summary.details:
            st.markdown(f"- {sentence}")
        # AI feedback may pick out only some of the changes, so name any it left out.
        written = " ".join([night_summary.headline, *night_summary.details]).casefold()
        left_out = [fact.label for fact in facts if fact.status == "change" and fact.label.casefold() not in written]
        if left_out:
            st.markdown(f"- Also changed: {', '.join(left_out)}.")
        source_label = {
            "Rule-based": "Standard summary",
            "Rule-based (AI unavailable)": "Standard summary (AI unavailable)",
            "Rule-based (AI fallback)": "Standard summary (AI could not provide a valid response)",
            "AI-generated": "AI-assisted summary",
        }.get(insight_source, insight_source)
        st.caption(f"{source_label}. {DISCLAIMER}")

    st.markdown("### The night at a glance")
    by_metric = {fact.metric: fact for fact in facts}
    show_metric_cards([by_metric[metric] for metric in GLANCE_METRICS if metric in by_metric])
    st.caption("The other tabs have every measurement, past nights, the night's timeline, temperature and comparisons.")

with metrics_tab:
    if is_apple:
        sdnn = None if apple_nights is None else apple_nights.loc[
            apple_nights["sleep_date"].eq(night), "hrv_sdnn_ms"
        ].mean()
        st.metric("Heart rate variability (SDNN)", "Unavailable" if pd.isna(sdnn) else format_value(sdnn, "ms"))
    if selected.empty:
        st.warning("No metrics are available for the selected night.")
    else:
        preferred_order = list(METRIC_LABELS)
        order = {name: index for index, name in enumerate(preferred_order)}
        selected["_order"] = selected["metric"].map(order).fillna(len(order))
        selected = selected.sort_values(["_order", "metric"]).drop(columns="_order")

        changed_metrics = selected.loc[selected["status"].eq("change")]
        normal_metrics = selected.loc[selected["status"].eq("normal")]
        unavailable_metrics = selected.loc[
            selected["status"].isin({"missing", "insufficient_history"})
            | selected["observed_value"].isna()
        ]

        def show_metric_group(title: str, explanation: str, frame: pd.DataFrame, empty_message: str) -> None:
            st.markdown(f"### {title}")
            if frame.empty:
                st.caption(empty_message)
                return
            st.caption(explanation)
            show_metric_cards(night_facts(frame, METRIC_LABELS))

        show_metric_group(
            "Changes to review",
            "Different enough from recent nights to be flagged.",
            changed_metrics,
            "Nothing was clearly different from usual.",
        )
        show_metric_group(
            "About the same as usual",
            "Within the range of this person's recent nights.",
            normal_metrics,
            "No measurements are in this group.",
        )
        if not unavailable_metrics.empty:
            show_metric_group(
                "Couldn't be compared",
                "A value is missing, or there aren't enough earlier nights yet.",
                unavailable_metrics,
                "",
            )

        if not selected.empty:
            with st.expander("Technical details and source notes"):
                st.caption(
                    "Difference = this night minus the comparison value. The z-score describes how far "
                    "a value is from its comparison average relative to the variation in previous nights."
                )
                details = selected.copy()
                details["threshold"] = details.apply(
                    lambda row: (
                        f"|difference| ≥ {format_value(row['threshold_value'], row['unit'])}"
                        if row["threshold_type"] == "absolute_difference" and pd.notna(row["threshold_value"])
                        else f"|z-score| ≥ {row['threshold_value']:g}"
                        if row["threshold_type"] == "absolute_z_score" and pd.notna(row["threshold_value"])
                        else "—"
                    ),
                    axis=1,
                )
                details["metric"] = details["metric"].map(METRIC_LABELS).fillna(details["metric"])
                details = details.rename(columns={
                    "metric": "Metric", "observed_value": "Observed", "baseline_value": "Baseline",
                    "difference": "Difference", "unit": "Unit", "baseline_window": "Baseline window",
                    "threshold": "Applied threshold", "baseline_std": "Baseline SD",
                    "z_score": "Z-score", "message": "Details", "status": "Status",
                })
                st.dataframe(
                    details[[
                        "Metric", "Observed", "Baseline", "Difference", "Unit", "Baseline window",
                        "Applied threshold", "Baseline SD", "Z-score", "Status", "Details",
                    ]].round(2),
                    hide_index=True,
                    use_container_width=True,
                )

with history_tab:
    show_history(participant_data, participant, baseline_window, METRIC_LABELS, selected_night=night)

with timeline_tab:
    show_night_timeline(participant, night, changes, aligned_dir=apple_dir, timezone=None if is_apple else LOCAL_TIMEZONE)
    show_sleep_stages(participant_data, night, use_ai, night_summary, insight_source)

with temperature_tab:
    if is_apple:
        st.markdown("### Sleeping wrist temperature")
        temperatures = None if apple_nights is None else apple_nights.dropna(subset=["wrist_temperature_c"])
        if temperatures is None or temperatures.empty:
            st.info("Wrist temperature is unavailable in these Apple Health results.")
        else:
            plot = temperatures.assign(sleep_date=pd.to_datetime(temperatures["sleep_date"])).rename(
                columns={"sleep_date": "Night", "wrist_temperature_c": "Wrist temperature (°C)"}
            )
            st.line_chart(plot.sort_values("Night"), x="Night", y="Wrist temperature (°C)")
            if not temperatures["sleep_date"].eq(night).any():
                st.info("Wrist temperature is unavailable for the selected night.")
    else:
        show_temperature_trend(
            participant_data, participant, baseline_window, night,
            use_participant_baselines=uploaded is None and GENERATED_PATH.exists(),
        )

with comparison_tab:
    show_metric_comparison(participant_data, night, available_only=is_apple)

with peers_tab:
    cohort_data = data.loc[data["baseline_window"].astype(str).eq(baseline_window)]
    show_peer_comparison(cohort_data, participant)

for extras_tab in extra_tabs:
    with extras_tab:
        show_extras(
            participant, night, baseline_window, participant_data,
            project_data=not is_apple and uploaded is None and GENERATED_PATH.exists(),
        )
