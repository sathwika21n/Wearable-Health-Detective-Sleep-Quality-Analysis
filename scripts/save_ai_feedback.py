"""Save AI feedback for chosen nights, so the dashboard can show it without internet or a key.

Run from the project root, with the AI key set up in .env:

    python scripts/save_ai_feedback.py par_17 2020-04-11 2020-04-12

Only the model's checked claims are saved, in outputs/saved_ai_feedback.json. The
dashboard checks them against the data again and writes the sentences itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))

import ai_insights  # noqa: E402
from data_loader import load_dashboard_data  # noqa: E402
from insights import night_facts  # noqa: E402


def save_night(data, participant: str, night: str, window: str, client=None) -> None:
    """Ask the model about one night and add its claims to the saved file."""
    history = data.loc[data["participant_id"].eq(participant) & data["baseline_window"].eq(window)]
    facts = night_facts(history.loc[history["night_date"].eq(night)])
    if not facts:
        raise ValueError(f"no results for {participant} on {night} ({window})")
    payload = ai_insights.build_feedback_payload(facts, history, night)
    feedback = ai_insights.generate_with_fallbacks(payload, client=client)

    path = ai_insights.SAVED_FEEDBACK_PATH
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved[ai_insights.saved_feedback_key(participant, night, window)] = {
        "reply": ai_insights.feedback_reply(feedback),
    }
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("participant")
    parser.add_argument("nights", nargs="+", help="dates such as 2020-04-11")
    parser.add_argument("--window", default="7_days", help="baseline window (default: 7_days)")
    parser.add_argument("--tries", type=int, default=3, help="attempts per night (default: 3)")
    args = parser.parse_args()

    data, _source = load_dashboard_data()
    failed = []
    for night in args.nights:
        for attempt in range(1, args.tries + 1):
            try:
                save_night(data, args.participant, night, args.window)
                print(f"{night}: saved")
                break
            except Exception as exc:  # busy free models are common, so wait and try again
                print(f"{night}: try {attempt} failed ({type(exc).__name__})")
                if attempt < args.tries:
                    time.sleep(30)
        else:
            failed.append(night)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
