"""Known-change test: how often do the flags catch a change we put there ourselves?

Takes nights the dashboard called normal, adds a change of a known size to one
measurement, and applies the same flag rule again. The share of nights that become
flagged is the catch rate for a change of that size.

This measures how sensitive the flags are to known changes. It does not measure
how often the flags are right about real nights, because the data has no record of
what really happened on them.

Run from the project root (after build_change_detection_table.py):
    python scripts/known_change_test.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "change_detection_results.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "known_change_test_results.csv"
WINDOW = "7_days"
FLAG_LIMIT = 2.0  # same limit as build_change_detection_table.py

# Small, medium and large change per measurement, in the direction people worry about.
KNOWN_CHANGES = {
    "sleeping_hr_avg_bpm": [3, 5, 8],
    "temperature_delta_c": [0.3, 0.5, 0.8],
    "total_sleep_min": [-60, -90, -120],
    "deep_sleep_min": [-15, -30, -45],
    "rem_sleep_min": [-30, -45, -60],
    "light_sleep_min": [-60, -90, -120],
    "awake_min": [30, 45, 60],
    "observed_awakenings_count": [1, 2, 3],
}
CAN_BE_NEGATIVE = {"temperature_delta_c"}
OUTPUT_COLUMNS = [
    "metric", "metric_label", "unit", "change", "nights_tested", "nights_caught", "percent_caught",
]


def normal_nights(table: pd.DataFrame, window: str = WINDOW) -> pd.DataFrame:
    """Rows the dashboard compared and called normal, with some spread to compare against."""
    return table.loc[
        table["baseline_window"].eq(window) & table["status"].eq("normal") & table["baseline_std"].gt(0)
    ]


def catch_rate(nights: pd.DataFrame, change: float, can_be_negative: bool = False) -> tuple[int, int]:
    """Nights tested and nights flagged after adding `change` to every night.

    A measurement that can't go below zero can't lose more than it had: a night with
    20 minutes of deep sleep can't lose 30. Those nights are left out, so every
    tested night received exactly the stated change.
    """
    if not can_be_negative:
        nights = nights.loc[nights["observed_value"] + change >= 0]
    changed = nights["observed_value"] + change
    z_score = (changed - nights["baseline_value"]) / nights["baseline_std"]
    return len(nights), int(z_score.abs().ge(FLAG_LIMIT).sum())


def run_test(table: pd.DataFrame, changes: dict[str, list[float]] = KNOWN_CHANGES) -> pd.DataFrame:
    """One row per measurement and size of change."""
    normal = normal_nights(table)
    rows = []
    for metric, sizes in changes.items():
        nights = normal.loc[normal["metric"].eq(metric)]
        if nights.empty:
            continue
        for change in sizes:
            tested, caught = catch_rate(nights, change, metric in CAN_BE_NEGATIVE)
            rows.append({
                "metric": metric,
                "metric_label": nights["metric_label"].iloc[0],
                "unit": nights["unit"].iloc[0],
                "change": change,
                "nights_tested": tested,
                "nights_caught": caught,
                "percent_caught": round(100 * caught / tested, 1) if tested else None,
            })
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    results = run_test(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
