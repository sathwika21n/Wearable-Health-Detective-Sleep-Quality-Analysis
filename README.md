# Wearable Health Detective

CS 4485, Fall 2026 · Team 7

Wearable Health Detective compares sleep, heart-rate, and temperature measurements
with the same participant's recent nights. Its Streamlit dashboard highlights
measurements that stand out and provides charts and plain-language summaries for
exploring them. The included Oura dataset contains 23 participants and 3,984 nights
from the IFH Affect dataset.

Flags are statistical comparisons, not diagnoses or proof that one measurement
caused another.

## Project Structure

| Path | Contents |
| --- | --- |
| `run.py` | Pipeline runner; builds needed results and starts Streamlit. |
| `requirements.txt` | Pinned Python dependencies. |
| `data/ifh_affect/` | Included raw Oura exports, organized by participant. |
| `aligned_data/` | Five-minute aligned tables used by analysis and timeline charts. |
| `scripts/` | Import, preprocessing, change detection, feature building, and analysis scripts. |
| `frontend/app.py` | Streamlit page and dashboard flow. |
| `frontend/data_loader.py`, `charts.py`, `history.py` | Input validation and chart/history views. |
| `frontend/insights.py`, `ai_insights.py` | Rule-based and optional AI-assisted summaries. |
| `frontend/report.py`, `sleep_stages.py`, `extras/` | PDF export, stage comparisons, and the nine Extras views. |
| `outputs/` | Generated dashboard tables, analysis results, and saved demo feedback. |
| `tests/` | Automated tests for data processing and dashboard components. |
| `.env.example`, `.github/workflows/` | Optional AI configuration template and continuous integration workflow. |

## Hardware and Software Requirements

- **Hardware:** No special hardware or sensors are required to run the included Oura dataset. An internet connection is needed only for live AI feedback or to install packages. Apple Health support requires a locally exported Apple Health `export.xml`; the app does not connect directly to a watch.
- **Operating system:** Windows 11, macOS, or Linux. CI runs on Ubuntu. Use a modern web browser to view the dashboard.
- **Python:** 3.12 or 3.13.
- **Python packages:** versions are pinned in `requirements.txt`.

| Use | Packages and tested versions |
| --- | --- |
| Data processing | pandas 3.1.0, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, openpyxl 3.1.5 |
| Dashboard and reports | streamlit 1.66.1, altair 6.3.0, matplotlib 3.11.2, reportlab 5.1.0, brotli 1.2.1 |
| Optional AI and configuration | openai 3.49.0, python-dotenv 1.2.4 |
| Tests | pytest 9.2.0 |

## Installation and Setup

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/sathwika21n/Wearable-Health-Detective-Sleep-Quality-Analysis.git
   cd Wearable-Health-Detective-Sleep-Quality-Analysis
   ```

2. Create and activate a virtual environment:

   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   ```bat
   :: Windows Command Prompt
   py -3 -m venv .venv
   .venv\Scripts\activate
   ```

3. Install the pinned dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. No data download, device pairing, or API key is needed for the standard Oura
   dashboard. To enable live AI feedback, copy `.env.example` to `.env` and set
   `OPENAI_API_KEY`. Keep `.env` private; it is ignored by Git.

### Optional Apple Health setup

Export Apple Health data from the Health app and unzip it. Keep the export and
generated files outside the repository because they contain personal data. From
the repository root on macOS/Linux, generate the dashboard inputs:

```bash
export APPLE_HEALTH_OUTPUT_DIR="$HOME/apple-health-local/aligned"
python scripts/import_apple_health.py "$HOME/apple-health-local/export.xml" --output-dir "$APPLE_HEALTH_OUTPUT_DIR"
python scripts/nightly_sleep_features.py --aligned-dir "$APPLE_HEALTH_OUTPUT_DIR" --output "$APPLE_HEALTH_OUTPUT_DIR/nightly_sleep_features.csv"
python scripts/build_change_detection_table.py --aligned-dir "$APPLE_HEALTH_OUTPUT_DIR" --awakening-file "$APPLE_HEALTH_OUTPUT_DIR/nightly_awakenings.csv" --output "$APPLE_HEALTH_OUTPUT_DIR/change_detection_results.csv"
```

When launching the dashboard, select **Apple Health / Apple Watch** as the data
source. For Windows PowerShell, set the same variable with
`$env:APPLE_HEALTH_OUTPUT_DIR = "$HOME\apple-health-local\aligned"` and use
`python -m streamlit run frontend/app.py` to launch it.

## How to Run

From the repository root, with the virtual environment active:

```bash
python run.py
```

The runner checks the included `aligned_data/` and `data/`, builds the dashboard's
change table when it is missing or outdated, and starts Streamlit. Open
**http://localhost:8501**; stop the server with Ctrl+C. The primary generated
dashboard input is `outputs/change_detection_results.csv`.

| Command | Purpose |
| --- | --- |
| `python run.py --check` | Report whether pipeline outputs are current. |
| `python run.py --no-dashboard` | Build required dashboard data without starting the web app. |
| `python run.py --all --force --no-dashboard` | Rebuild analysis tables as well as dashboard data. |
| `python run.py --from-raw` | Re-align the raw Oura exports, then update dependent dashboard data. |
| `python -m streamlit run frontend/app.py` | Start the dashboard directly after building its input. |

In the dashboard, choose a source, participant, comparison window, and night.
Windows are based on previous recorded nights (1, 7, 14, or 30), not calendar
days. The default is 7 nights. The app can also accept an uploaded results CSV or
download a participant PDF for a selected date range. For a quick sample, use
`frontend/sample_sleep_dashboard.csv` as the uploaded CSV.

The tabs provide an overview and rarity summary, metric details, history,
sleep-stage/heart-rate timeline, temperature trend, metric and participant
comparisons, and Extras: nine further views (known-change test, late bedtimes,
HRV and breathing, body strain, similar nights, bedtime regularity, a
sensitivity slider, shifts in what's normal, and a night replay). Add
`?extras=off` to the URL to hide Extras for that visit.

**Optional AI:** The sidebar toggle enables AI-assisted summaries. Pre-generated
feedback is included for participant `par_17` on `2020-01-30`, `2020-04-11`, and
`2020-04-12` with the previous-7-nights window, so those nights need no key or
internet access. Other live AI feedback requires a configured provider and an
internet connection. If AI is unavailable, the dashboard uses its standard
summary.

## Testing and Reproduction

Run the automated tests from the repository root:

```bash
python -m pytest -q
```

The tests use small synthetic inputs and do not require an API key or wearable.
They cover core data processing, change rules, dashboard loading, charts,
summaries, reports, Extras, and the pipeline runner.

To regenerate the main analysis results:

| Result | Command | Output |
| --- | --- | --- |
| Dashboard change flags | `python scripts/build_change_detection_table.py` | `outputs/change_detection_results.csv` |
| Nightly correlations | `python scripts/nightly_correlations.py` | `outputs/correlation_results/` |
| Sleep-score model evaluation | `python scripts/build_sleep_score_dataset.py` then `python scripts/evaluate_sleep_score_model.py` | `outputs/sleep_score_model_results/` |
| Heart rate before awakenings | `python scripts/awakening_hr_windows.py` | `outputs/awakening_hr_windows_rem.csv` |
| Project analysis outputs | `python run.py --all --force --no-dashboard` | Tables under `outputs/` |

The scripts above read the repository's included data and aligned files. To
re-align from the raw Oura exports before rebuilding, use
`python run.py --from-raw --all --force --no-dashboard`.

## Known Issues and Limitations

- A flag means a value crossed a statistical rule; there is no clinical ground truth to establish that a flag is medically meaningful.
- Wearable sleep-stage estimates and awakening times are limited by the source data's five-minute resolution. Temperature is a nightly deviation, not a continuous temperature trace.
- The previous-night comparison is more sensitive than longer windows; the dashboard defaults to 7 nights.
- The dataset has no age or gender information, so participant comparisons are not demographically matched. Group averages are descriptive, not targets.
- Apple Health fields vary with device and recording settings. Apple HRV is SDNN; Oura HRV is RMSSD. Some values may be unavailable.
- Live AI depends on an external provider, an API key, and network access. Responses may be delayed or unavailable; the standard summary remains available. When enabled for nights without saved feedback, selected measurements and recent values are sent to the configured provider.
- The sleep-score model did not outperform the average-score baseline in the reported evaluation; it is included for analysis and is not used by the dashboard.
