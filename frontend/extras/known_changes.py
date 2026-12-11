"""Extra: results of the known-change test (scripts/known_change_test.py)."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from insights import format_amount


TITLE = "Known-change test"  # name in the Extras picker
ORDER = 1  # position in the picker


RESULTS_PATH = Path(__file__).resolve().parents[2] / "outputs" / "known_change_test_results.csv"
BAR_COLOR = "#2a78d6"
MUTED_COLOR = "#8a8984"


def describe_change(label: str, change: float, unit: str) -> str:
    """For example 'Deep sleep, 30 min less'."""
    amount = f"{abs(change):g} °C" if unit == "°C" else format_amount(abs(change), unit)
    word = {"min": ("more", "less"), "count": ("more", "fewer")}.get(unit, ("higher", "lower"))[change < 0]
    return f"{label}, {amount} {word}"


def chart_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Add reading text and keep the order of the results file."""
    rows = results.dropna(subset=["percent_caught"]).copy()
    rows["what"] = [
        describe_change(label, change, unit)
        for label, change, unit in zip(rows["metric_label"], rows["change"], rows["unit"])
    ]
    rows["share"] = rows["percent_caught"].round().astype(int)
    rows["share_text"] = rows["share"].astype(str) + "%"
    return rows


def with_gaps(rows: pd.DataFrame) -> pd.DataFrame:
    """Add an empty line between measurements so the chart reads in groups."""
    groups = [group for _, group in rows.groupby("metric", sort=False)]
    spaced = groups[:1]
    for number, group in enumerate(groups[1:], start=1):
        spaced += [pd.DataFrame({"what": [" " * number], "share": [0], "share_text": [""]}), group]
    return pd.concat(spaced, ignore_index=True)


def catch_chart(rows: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(with_gaps(rows)).encode(
        y=alt.Y("what:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, ticks=False, domain=False)),
        x=alt.X(
            "share:Q", title="Share of nights caught (%)",
            scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=[0, 25, 50, 75, 100]),
        ),
        tooltip=[
            alt.Tooltip("what:N", title="Change we added"),
            alt.Tooltip("share_text:N", title="Nights caught"),
            alt.Tooltip("nights_tested:Q", title="Nights tested", format=","),
        ],
    )
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, size=14)
    text = base.mark_text(align="left", dx=5, color=MUTED_COLOR).encode(text="share_text:N")
    return alt.layer(bars, text).properties(height=alt.Step(19))


def show(selection) -> None:
    st.markdown("### Would the dashboard notice?")
    if not RESULTS_PATH.exists():
        st.info("The test has not been run yet. Run `python scripts/known_change_test.py` first.")
        return
    rows = chart_rows(pd.read_csv(RESULTS_PATH))
    if rows.empty:
        st.info("The test results are empty. Run `python scripts/known_change_test.py` again.")
        return
    st.markdown(
        "We took real nights that the dashboard called normal, added a change of a known size, "
        "and checked whether the dashboard flagged it."
    )
    best, worst = rows.loc[rows["share"].idxmax()], rows.loc[rows["share"].idxmin()]
    st.markdown(
        f"- **Caught most often:** {best['what']} ({best['share_text']} of nights)\n"
        f"- **Missed most often:** {worst['what']} (caught on only {worst['share_text']} of nights)"
    )
    st.altair_chart(catch_chart(rows), use_container_width=True)
    st.caption(
        "Results for all participants together, compared with each person's previous 7 nights. "
        "Nights that couldn't lose the full amount (for example 20 minutes of deep sleep can't lose 30) are left out. "
        "Sleep stages vary a lot from night to night, so smaller changes in them are easily missed. "
        "This shows how sensitive the flags are to changes we added ourselves, not how accurate they are in real life."
    )
