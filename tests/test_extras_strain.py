"""Tests for the body strain extra."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

from extras.strain import add_strain, expected_by_chance, signal_sentence  # noqa: E402


def make_nights(**last_night):
    """Seven ordinary nights, then one with the given values."""
    ordinary = {"heart_rate": 60.0, "temperature": 0.0, "breathing": 15.0, "hrv": 50.0}
    rows = [{name: value + (0.1 if i % 2 else -0.1) for name, value in ordinary.items()} for i in range(7)]
    rows.append({**ordinary, **last_night})
    return pd.DataFrame(rows).assign(participant_id="par_1")


def test_alert_needs_all_four_signals():
    everything = add_strain(make_nights(heart_rate=65, temperature=0.5, breathing=16, hrv=40))
    assert everything["strain"].tolist() == [False] * 7 + [True]
    three = add_strain(make_nights(heart_rate=65, temperature=0.5, breathing=16))
    assert not three["strain"].any()
    assert three["signals_moved"].iloc[-1] == 3


def test_direction_matters():
    assert not add_strain(make_nights(heart_rate=65, temperature=0.5, breathing=16, hrv=60))["strain"].any()


def test_missing_measurement_means_no_comparison():
    nights = add_strain(make_nights(heart_rate=65, temperature=0.5, breathing=16, hrv=float("nan")))
    assert not nights["comparable"].iloc[-1]
    assert not nights["strain"].any()


def test_expected_by_chance_multiplies_the_shares():
    nights = pd.DataFrame({
        "comparable": [True] * 4,
        **{f"{name}_moved": [True, True, False, False] for name in ("heart_rate", "temperature", "breathing", "hrv")},
    })
    assert expected_by_chance(nights) == 0.25


def test_text_never_mentions_illness():
    text = (Path(__file__).resolve().parents[1] / "frontend" / "extras" / "strain.py").read_text(encoding="utf-8").lower()
    assert not any(word in text for word in ("illness", " ill ", "sick", "infection", "fever"))


def test_card_tells_a_small_rise_apart_from_no_rise():
    row = pd.Series({"heart_rate": 54.0, "heart_rate_usual": 53.0, "heart_rate_moved": False})
    assert signal_sentence(row, "heart_rate") == "A little higher than usual, not enough to count"
    lower = row.copy(); lower["heart_rate"] = 52.0
    assert signal_sentence(lower, "heart_rate") == "Not higher than usual"
    moved = row.copy(); moved["heart_rate_moved"] = True
    assert signal_sentence(moved, "heart_rate").startswith("**Higher than usual**")
