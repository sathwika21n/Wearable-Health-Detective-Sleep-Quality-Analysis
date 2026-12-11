"""Tests for AI feedback saved ahead of time. No test needs a key or the network."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("frontend", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / folder))

import ai_insights  # noqa: E402
import save_ai_feedback  # noqa: E402
from ai_insights import SAVED_FEEDBACK_PATH, get_summary  # noqa: E402
from data_loader import GENERATED_PATH, load_dashboard_data  # noqa: E402
from insights import night_facts  # noqa: E402
from test_ai_insights import GOOD_REPLY, NIGHT, SHOWN, facts, history  # noqa: E402


@pytest.fixture
def saved_file(tmp_path, monkeypatch):
    path = tmp_path / "saved.json"
    monkeypatch.setattr(ai_insights, "SAVED_FEEDBACK_PATH", path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ai_insights.clear_cache()
    return path


def save(path, reply=GOOD_REPLY, key=f"par_1 {NIGHT} 7_days"):
    path.write_text(json.dumps({key: {"reply": reply}}), encoding="utf-8")


def test_saved_night_is_shown_without_a_key(saved_file):
    save(saved_file)
    summary, source = get_summary(facts(), use_ai=True, history=history(), night=NIGHT)
    assert source == "Pre-generated AI"
    assert summary.details == SHOWN


def test_saved_night_is_not_used_when_ai_is_off(saved_file):
    save(saved_file)
    assert get_summary(facts(), history=history(), night=NIGHT)[1] == "Rule-based"


@pytest.mark.parametrize("key", [f"par_2 {NIGHT} 7_days", f"par_1 {NIGHT} 30_days", "par_1 2026-04-23 7_days"])
def test_other_nights_are_not_affected(saved_file, key):
    save(saved_file, key=key)
    assert get_summary(facts(), use_ai=True, history=history(), night=NIGHT)[1] == "Rule-based (AI unavailable)"


def test_saved_claim_that_no_longer_matches_the_data_is_ignored(saved_file):
    save(saved_file, dict(GOOD_REPLY, this_night=[{"metric": "deep_sleep_min", "direction": "higher"}]))
    assert get_summary(facts(), use_ai=True, history=history(), night=NIGHT)[1] == "Rule-based (AI unavailable)"


@pytest.mark.parametrize("content", ["not json", "[]", '{"par_1 2026-04-24 7_days": {}}'])
def test_damaged_file_falls_back(saved_file, content):
    saved_file.write_text(content, encoding="utf-8")
    assert get_summary(facts(), use_ai=True, history=history(), night=NIGHT)[1] == "Rule-based (AI unavailable)"


def test_script_saves_claims_that_the_dashboard_can_show(saved_file):
    reply = SimpleNamespace(output_text=json.dumps(GOOD_REPLY))
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: reply))
    save_ai_feedback.save_night(history(), "par_1", NIGHT, "7_days", client=client)
    assert json.loads(saved_file.read_text(encoding="utf-8"))[f"par_1 {NIGHT} 7_days"]["reply"] == GOOD_REPLY
    assert get_summary(facts(), use_ai=True, history=history(), night=NIGHT)[0].details == SHOWN


@pytest.mark.skipif(not GENERATED_PATH.exists(), reason="needs the generated results (python run.py)")
def test_every_committed_night_still_matches_the_results(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    data, _ = load_dashboard_data()
    for key in json.loads(SAVED_FEEDBACK_PATH.read_text(encoding="utf-8")):
        participant, night, window = key.split(" ")
        rows = data.loc[data["participant_id"].eq(participant) & data["baseline_window"].eq(window)]
        selected = night_facts(rows.loc[rows["night_date"].eq(night)])
        assert get_summary(selected, use_ai=True, history=rows, night=night)[1] == "Pre-generated AI", key
