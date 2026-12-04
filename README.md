# Wearable-Health-Detective-Sleep-Quality-Analysis

## Repository layout

- `scripts/` contains the Python analysis and data-processing scripts.
- `data/` contains the source participant data.
- `aligned_data/` contains timestamp-aligned participant CSVs.
- `outputs/` contains generated tables, reports, and analysis results.
- `frontend/` contains the Streamlit dashboard.

Run the commands below from the repository root.

Team 7
Team members: Sathwika Thatiparthi, Hai Nguyen, Nitin Thota, Abhiram Gunna, Youngjun Ryoo, Joshua Feng

# Importance of the Topic

Sleep is an important health metric because poor or irregular sleep can affect a person's overall health, daily performance, and well-being. Wearable devices can collect large amounts of sleep-related data, but users may have difficulty understanding what the data means or recognizing changes in their sleep patterns.

Our project aims to analyze wearable sleep data to identify important patterns such as sleep duration, sleep stages, awakenings, and changes in sleep quality. By combining sleep information with other measurements such as heart rate and skin temperature, the system can identify relationships between different health metrics.

The goal is not just to display sleep data, but to act as a "Sleep Detective" that helps users understand what changed, when it changed, and possible factors associated with the change. This directly addresses the data-overload problem discussed in the course slides, where wearable devices generate thousands of data points but users may not understand why their health metrics changed.
The project will primarily analyze three modalities:
Sleep
Heart Rate
Skin Temperature

# Project Goals

Our project has three main goals:
Analyze sleep quality and sleep patterns
Use the existing sleep-stage labels in the DREAMT dataset.
Calculate metrics such as total sleep time, time spent in each sleep stage, and number of awakenings.
Analyze relationships between sleep, heart rate, and skin temperature
Compare sleep-related metrics with heart rate and skin temperature.
Identify correlations and patterns without claiming direct causation.
Present sleep trends and insights to the user
Display results through graphs, timelines, and dashboards.
Provide simple, user-friendly explanations of important sleep changes.

# Pipeline

1. Data Input
   Load sleep-stage, heart-rate, skin-temperature, and timestamp data.
2. Data Preprocessing
   Clean and organize the dataset.
   Handle missing values.
   Align the different signals by time.
3. Sleep Analysis
   Calculate:
   Total sleep time
   Time in each sleep stage
   Deep sleep duration
   REM sleep duration
   Wake periods
   Number of awakenings
4. Heart Rate Analysis
   Calculate sleeping heart-rate statistics.
   Analyze heart-rate changes during different sleep stages.
5. Skin Temperature Analysis
   Analyze nighttime skin-temperature trends.
   Compare temperature across different sleep stages.
6. Multi-Modal Analysis
   Compare sleep metrics with heart-rate and skin-temperature measurements.
   Identify statistical relationships and useful patterns.
7. Pattern / Change Detection
   Detect unusual or meaningful sleep changes.
   Use statistical and rule-based methods to identify changes from normal patterns.
8. Visualization
   Display results using graphs, timelines, and dashboards.
9. User Insights
   Provide simple explanations of detected sleep patterns and changes.
   Optional AI-generated summaries may be added if time allows.

# Project Flow

```mermaid
graph TD
    A[Longitudinal Data<br/>320 nights] --> B[Data Loading & Preprocessing]
    
    subgraph Files
        B --> B1[sleep_hypnogram.csv<br/>5-min Sleep Stages]
        B --> B2[heart_rate.csv<br/>5-min HR / HRV]
        B --> B3[sleep.csv<br/>Temp Delta & Oura validation]
    end

    Files --> C[Nightly Feature Extraction]
    
    C -->|Sleep| C1[Total, Deep, REM, Light, Awake, Stage Changes]
    C -->|Heart| C2[Avg HR, Min HR, HRV, HR by Stage]
    C -->|Temp| C3[Nightly Temp Delta]

    C1 & C2 & C3 --> D[Create Nightly Dataset]
    D --> E[Rolling Personal Baseline<br/>Previous 30 Nights]
    E --> F[Selected Night]
    F --> G[Compare Selected Night vs Baseline]
    G --> H[Change / Anomaly Detection]

    H --> I[Change Detection<br/>Unusual deviation]
    H --> J[Pattern Analysis<br/>Cross-night correlations]
    H --> K[Normal Night<br/>No meaningful deviation]

    I & J & K --> L[Dashboard + LLM Insight]
```

## Installing dependencies

All scripts and the dashboard use the packages listed in `requirements.txt`:

```bash
python3 -m pip install -r requirements.txt
```

## Running everything with one command

After installing, this builds whatever the dashboard needs and opens it:

```bash
python3 run.py
```

`run.py` goes through the pipeline in order and only reruns a step when its
output is missing or older than its inputs:

1. Align raw data into 5-minute rows (`scripts/explore_data.py`)
2. Build the dashboard's change-detection table (`scripts/build_change_detection_table.py`)
3. Nightly sleep features (`scripts/nightly_sleep_features.py`)
4. Sleep-score model dataset (`scripts/build_sleep_score_dataset.py`)
5. Prior-10-night participant baselines (`scripts/participant_baselines.py`)
6. Heart-rate windows before each awakening (`scripts/awakening_hr_windows.py`)

By default only step 2 is rebuilt, since the aligned data and analysis tables
are already committed. Useful options:

| Command | What it does |
| --- | --- |
| `python3 run.py --check` | List each step and whether it is up to date, without running anything |
| `python3 run.py --no-dashboard` | Build the outputs but don't open the dashboard |
| `python3 run.py --all` | Also rebuild the analysis tables (steps 3–6) when they're out of date |
| `python3 run.py --from-raw` | Also re-align the raw data in `data/ifh_affect` (step 1, slow) |
| `python3 run.py --force` | Rerun the selected steps even if they look up to date |

## Timestamp alignment and exported fields

Run `python3 scripts/explore_data.py` to regenerate `aligned_data/par_*_aligned.csv`.
These are CSV files that can be opened in Excel. Each file contains one
participant, so neither `participant_id` nor the raw Unix timestamp is exported.
The raw timestamps measure milliseconds since the Unix epoch, not the sampling
interval. Signals are sampled at approximately five-minute intervals.

`datetime_utc`, `sleep_start_utc`, and `sleep_end_utc` use
`YYYY-MM-DD HH:MM:SS`. All three remain in UTC; the previous `+00:00` suffix
meant a zero offset from UTC. No participant local timezone is assumed.
`date` retains the source sleep record's night date. Alignment uses timezone-aware
timestamps internally and an exact outer join within each source sleep window;
unmatched measurements remain blank rather than being interpolated.

The README's proposal goals map to these exported inputs:

| Proposal measurement | Exported fields |
| --- | --- |
| Sleep stages and wake periods | `hypnogram_level`, `hypnogram_class`, `datetime_utc` |
| Total sleep, deep, REM, light, and awake duration | `night_total_sleep_seconds`, `night_deep_sleep_seconds`, `night_rem_sleep_seconds`, `night_light_sleep_seconds`, `night_awake_seconds` |
| Time in bed and sleep efficiency | `night_time_in_bed_seconds`, `night_sleep_efficiency_percent` |
| Awakenings and stage changes | `night_observed_awakenings`, `night_observed_stage_changes` |
| Heart rate and HRV by stage | `heart_rate`, `heart_rmssd` alongside the sleep-stage labels |
| Nightly heart-rate and HRV summaries | `night_hr_average`, `night_hr_lowest`, `night_hrv_rmssd` |
| Nightly temperature deviation | `temperature_delta` from `sleep.csv` |

Nightly values repeat on every signal row belonging to that sleep record. Do not
sum these repeated values or treat them as independent observations; reduce to
one record per sleep window for nightly trends and cross-night correlations.
Duration summaries are copied from Oura rather than estimated by counting labels.
Observed awakenings count sleep-to-awake transitions between consecutive
five-minute labels. Stage changes count any change between consecutive valid
labels. Neither count bridges gaps, and a night beginning awake does not count
as an awakening. These are coarse observed counts, not clinical arousal counts.
### Awakening Detection Rule

An awakening is defined as a transition from a valid sleep stage
(`light`, `deep`, or `rem`) to `awake` between consecutive 5-minute
sleep-stage samples.

- Consecutive `awake` labels are treated as one awakening.
- A single 5-minute awake period is retained as a short wake period.
- Missing or invalid sleep-stage labels are treated as unknown.
- Transitions are not counted across timestamp gaps greater than 5 minutes.
- If a sleep window begins in the `awake` state, that period contributes to
  total awake time but does not count as an awakening.
- Total awake time is calculated as the number of `awake` epochs × 5 minutes.

The available files contain a nightly temperature deviation, not absolute skin
temperature or a temperature time series. Repeating this nightly measurement
does not provide within-night or stage-specific temperature trends; those proposal
goals require additional data. Missing source temperatures remain blank.
The README also mentions DREAMT, but this script processes the local IFH Affect
Oura files. Baselines, correlations, anomaly detection, and dashboards are later
analysis steps, not outputs of timestamp alignment.

### Heart rate before waking

`python3 scripts/pre_waking_hr_rise.py` measures, for every awakening, how much heart
rate has risen by the time the person wakes and roughly when the rise starts. It uses
the awakening rule above (stage labels are compared case-insensitively, so `REM` counts
as sleep) and writes:

- `outputs/pre_waking_hr_rise.csv`: one row per awakening, with the heart rate 30, 25,
  20, 15, 10 and 5 minutes before waking and the night's sleeping heart rate (the
  average over that night's light, deep and REM epochs).
- `outputs/pre_waking_hr_nightly.csv`: one row per participant-night, with the number of
  awakenings, how many showed a rise, the average and largest rise, and the last
  observed awakening's result (the `final_wake_*` columns).

`is_final_wake` marks the last observed awakening for that date: the last recorded
change from sleep to awake, whatever time it happened. It isn't checked against a
morning wake-up time, so it shouldn't be read as the final morning wake.

How each awakening is judged:

- **Rise** is the heart rate 5 minutes before waking minus that night's sleeping heart
  rate. It also reports the change from 30 to 5 minutes before waking.
- **Status** is `rise` when heart rate 5 minutes before waking is at least 3 bpm above
  sleeping heart rate (change with `--threshold`), otherwise `no_rise`. It is
  `insufficient_data` when the 5-minute sample or the sleeping heart rate is missing, or
  fewer than 3 of the 6 samples exist.
- **Rise start** is the earliest sample of the unbroken run of samples, ending 5 minutes
  before waking, that are all at or above the threshold. A value of 30 means heart rate
  was already raised for the whole 30-minute window.
- Heart-rate readings of 0 are sensor gaps and are treated as missing; nothing is
  interpolated.

Limitation: heart rate and sleep stages are sampled every 5 minutes, so the rise start
is only known to the nearest 5 minutes, and the last sample is up to 5 minutes before
the actual wake time. Shorter changes right before waking can't be seen in this data.

### Nightly feature extraction

Run the feature pipeline from the project root after generating or updating the
aligned CSVs:

```bash
python3 scripts/explore_data.py
python3 scripts/nightly_sleep_features.py
```

The second command writes `outputs/nightly_sleep_features.csv`, with
one row per participant sleep window. To use another input or output location,
pass `--aligned-dir` and `--output`:

```bash
python3 scripts/nightly_sleep_features.py \
  --aligned-dir aligned_data \
  --output outputs/nightly_sleep_features.csv
```

The table includes `participant_id`, `sleep_date`, and UTC sleep-window start
and end timestamps. `total_sleep_time_min`, `deep_sleep_min`, `rem_sleep_min`,
`light_sleep_min`, and `awake_min` come from the Oura nightly summary fields,
converted from seconds to minutes. `observed_awakenings_count` and
`observed_stage_changes_count` are the aligned Oura transition counts described
above. The script collapses repeated row-level summaries to one sleep-window
record and stops with an error if a summary value conflicts within that window.
Duration columns use minutes; count columns use counts. Missing source values
remain blank in the CSV.

### Sleep-score modeling table

Run `python3 scripts/build_sleep_score_dataset.py` to create
`outputs/model_ready_sleep_score.csv`, with one labeled row per participant-night and
Oura's overall `score` as `target_sleep_score`. The model-input whitelist is
`average_heart_rate_bpm`, `lowest_heart_rate_bpm`, `hrv_rmssd_ms`,
`average_breath_rate_bpm`, and `temperature_delta_c`. The script deliberately
excludes every `score_*` component and sleep metrics used to form Oura's Sleep
Score, including sleep duration, stage durations, efficiency, latency,
restfulness, and timing. Only the listed features are exported, so additional
source fields cannot silently enter the model table. Missing feature values
remain blank for downstream preprocessing; the script does not impute them.
`participant_id` and `sleep_date` are retained as identifiers for grouped
evaluation and should not be passed as predictors by default.

The output is a model-ready labeled feature table, not a trained model or a
validation result. For evaluation, split by participant (rather than randomly
by night) if the goal is to estimate performance on previously unseen users.

### Import Apple Health data locally

Use the unzipped Apple Health `export.xml` and a dedicated output folder outside
the repository. Both the XML and the generated CSVs contain personal data.

```bash
python3 scripts/import_apple_health.py ~/apple-health-local/export.xml \
  --output-dir ~/apple-health-local/aligned
```

The importer writes `par_apple_aligned.csv` and `nightly_awakenings.csv`. The
`date` is the local date of the final asleep interval's end, using its exported
UTC offset. The aligned timestamps are UTC. The importer starts a new session
after a gap of at least two hours and selects the session with the most
observed sleep per local wake date.

Core sleep maps to light sleep. Unspecified sleep counts toward total sleep
with a blank stage label. When overlapping records agree that you were asleep
but disagree on the stage, that time also counts toward total sleep with a blank
stage label. If any observed sleep lacks a stage, the nightly light, deep, and
REM totals are left blank so partial durations cannot trigger change flags.
Sleep-versus-awake conflicts and uncovered intervals stay unknown.
Awakening counts use adjacent, known five-minute sleep-to-awake states, including
sleep with an unknown stage. Nightly durations come
from the source intervals. Heart rate (bpm) and
`heart_sdnn_ms` (milliseconds) average samples within each five-minute bin.
`wrist_temperature_c` is the mean of available readings overlapping the sleep
window, repeated as a nightly value. Oura RMSSD and `temperature_delta` fields
stay blank for Apple data.

Generate the Apple dashboard inputs and run Streamlit with the output directory
configured explicitly:

```bash
export APPLE_HEALTH_OUTPUT_DIR="$HOME/apple-health-local/aligned"
python3 scripts/nightly_sleep_features.py \
  --aligned-dir "$APPLE_HEALTH_OUTPUT_DIR" \
  --output "$APPLE_HEALTH_OUTPUT_DIR/nightly_sleep_features.csv"
python3 scripts/build_change_detection_table.py \
  --aligned-dir "$APPLE_HEALTH_OUTPUT_DIR" \
  --awakening-file "$APPLE_HEALTH_OUTPUT_DIR/nightly_awakenings.csv" \
  --output "$APPLE_HEALTH_OUTPUT_DIR/change_detection_results.csv"
streamlit run frontend/app.py
```

On Windows PowerShell, use the following from the repository root after
installing the dependencies and extracting `export.xml`:

```powershell
$env:APPLE_HEALTH_OUTPUT_DIR = Join-Path $HOME "apple-health-local/aligned"
python scripts/import_apple_health.py (Join-Path $HOME "apple-health-local/export.xml") --output-dir "$env:APPLE_HEALTH_OUTPUT_DIR"
python scripts/nightly_sleep_features.py --aligned-dir "$env:APPLE_HEALTH_OUTPUT_DIR" --output "$env:APPLE_HEALTH_OUTPUT_DIR/nightly_sleep_features.csv"
python scripts/build_change_detection_table.py --aligned-dir "$env:APPLE_HEALTH_OUTPUT_DIR" --awakening-file "$env:APPLE_HEALTH_OUTPUT_DIR/nightly_awakenings.csv" --output "$env:APPLE_HEALTH_OUTPUT_DIR/change_detection_results.csv"
python -m streamlit run frontend/app.py
```

In the sidebar, choose **Apple Health / Apple Watch** under **Data source**.
**Oura / public dataset** is the default and runs without Apple files or settings.
The aligned file supplies the timeline, and the nightly feature file supplies
the nightly mean of populated HRV bins and the wrist temperature trend. Regenerate
nightly features if you created them with an earlier version of the importer.
Apple Watch models and recording settings may leave some metrics unavailable.
Apple HRV uses SDNN and Oura HRV uses RMSSD. The dashboard displays Apple SDNN
and absolute wrist temperature separately from the change-detection comparisons.
Apple insights use the available change-detection metrics. AI is off by default
and sends summary measurements to the configured provider only when enabled.

### Streamlit sleep dashboard

`python3 run.py` builds the dashboard-ready table and starts the dashboard (see
"Running everything with one command" above). To do the same steps by hand,
generate the table from `aligned_data/`, then run the dashboard from the project
root. If dependencies are missing, install them with:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/build_change_detection_table.py
streamlit run frontend/app.py
```

The generator writes `outputs/change_detection_results.csv`, which the dashboard loads
automatically when present. It uses the aligned nightly data and the prior-night
windows and flag rules documented in `scripts/baseline_deviations.py`; the existing
multi-window Excel workbook is also produced by `baseline_deviations.py`, which
now writes the same CSV after saving the workbook. The
dashboard sidebar lets users select a participant, baseline window, and night,
or upload another CSV in the same format. If the generated CSV is absent, the
page falls back to `frontend/sample_sleep_dashboard.csv`.
The dashboard tabs separate the overview, metric details, night timeline,
temperature trend, and metric comparisons. The sidebar selections apply to all tabs.

The **Compare nightly metrics** section plots paired observations from all
available nights for the selected participant and baseline window, using the
current dashboard data source (including uploads or sample data). Choose a
comparison to see its axes, number of paired nights, and, when there are at
least three pairs and both metrics vary, the within-participant Pearson correlation. Missing
measurements are excluded; correlations describe associations, not causes.
The orange diamond highlights the selected night when both values are present;
the dashed line summarizes the straight-line pattern across paired nights.
For generated project results, the temperature trend uses
`outputs/participant_baselines.csv` when available; uploaded and sample data
use their own supplied baselines.
Its red diamonds mark temperature changes flagged by the selected window's
rule; the shaded temperature band is a visual reference and is not
necessarily that rule. The selected night's status and flag details appear
above the chart.

The dashboard can export a participant PDF summary from the sidebar. Choose a
participant, baseline window, and report date range, then select **Download
participant report (PDF)**. The report includes first-to-latest metric summaries,
nightly trend charts, detected changes with their supplied baseline values and
thresholds, and missing-data or short-history records. It reports supplied flags
without recalculating them and describes patterns without causal or diagnostic
claims. The PDF export uses ReportLab, included in `requirements.txt`.

The input is **long format**, with one row per participant, night, metric, and
baseline window. Required columns are:

| Field | Meaning |
| --- | --- |
| `participant_id` | Participant identifier used for selection. |
| `night_date` | Night date in `YYYY-MM-DD` format. |
| `metric` | Stable metric key, such as `total_sleep_min` or `sleeping_hr_avg_bpm`. |
| `unit` | Display unit, such as `min`, `bpm`, `count`, `ms`, or `°C`. |
| `observed_value` | Value measured for the selected night; blank if missing. |
| `baseline_value` | Reference value for the comparison window; blank if unavailable. |
| `difference` | Observed minus baseline, in the metric's unit; blank if not calculable. |
| `baseline_window` | Comparison-window key, such as `7_days` (shown as “Previous 7 nights”). |
| `baseline_nights` | Number of valid prior nights used. |
| `minimum_nights` | Minimum valid prior nights required for this comparison. |
| `threshold_type` | `absolute_difference` for the one-night comparison or `absolute_z_score` for longer windows. |
| `threshold_value` | Applied threshold: 10 units by default, 5 bpm for sleeping HR, 0.5 °C for temperature; z-score threshold 2.0 for longer windows. |
| `status` | One of `change`, `normal`, `missing`, or `insufficient_history`. |
| `message` | Optional plain-language note shown with the metric or flag. |

The generated file also includes `baseline_std` and `z_score` to support auditing
longer-window comparisons. `baseline_window` values are `1_day`, `7_days`,
`14_days`, and `30_days`; these windows count prior observed nights, not calendar
days. The dashboard displays the selected window's observed value, baseline,
difference, applied threshold, and flag status.

For `missing`, keep the row and set the missing measurement to blank. For
`insufficient_history`, keep the observed value but leave baseline and
difference blank and populate the baseline counts. A selected
participant-night-window must have at most one row per metric. The dashboard
displays supplied statuses and does not recalculate baselines or thresholds.

## Optional AI Insights

AI-generated insights are optional. Without an API key, the dashboard uses the rule-based summary.

With the toggle on, `frontend/ai_insights.py` sends the night's computed results (no participant ID or dates) to the OpenAI API and asks for three kinds of feedback as structured JSON:

- **This night:** what stood out compared with the person's baseline, and which changes happened together.
- **Recent nights:** how the night fits the previous 7 nights, when the app passes the participant's history.
- **Habit tips:** up to 3 general sleep habits, picked from the fixed list in `HABIT_TIPS`, so the dashboard never shows the model's own advice.

The model never writes text that reaches the screen. It replies with structured claims only: which measurements to mention and the direction of each (higher, lower, usual, not enough history, missing), which changes happened on the same night, recent-nights patterns from a fixed list (for example "lower than on any previous night"), and habit tip ids tied to a measurement that changed. Every claim is checked against the data (the direction must match the measurement's status and the sign of its difference, a pattern must hold for the previous values, recent-night claims need history), and the sentences are then written from templates with the data's own values. A reply with any wrong claim, or anything outside the response schema, is thrown away. Any failed check, error or timeout falls back to the rule-based summary. Accepted replies are cached in memory, so changing other controls doesn't call the API again for the same night. The tests in `tests/test_ai_insights.py` use a fake client and need no key.

To enable AI insights:
1. Copy `.env.example` to `.env`
2. Add your OpenAI API key to `.env`
3. Install dependencies with `python -m pip install -r requirements.txt`
4. Run with `python -m streamlit run frontend/app.py`

Do not commit `.env`.

The AI insights also work through [OpenRouter](https://openrouter.ai), which has free models. Put your OpenRouter key in `OPENAI_API_KEY`, set `OPENAI_BASE_URL=https://openrouter.ai/api/v1`, and set `OPENAI_MODEL` to a free model that supports structured outputs (for example `baidu/ernie-5.5-flash-preview:free`). Free accounts get 50 requests a day, and replies are cached per night.

Free models can be busy, slow or removed, so `OPENAI_FALLBACK_MODELS` can list backup models, comma-separated, to try in order when the main model errors, times out or gives a reply that fails the checks. The rule-based summary is still the last resort. For example:

```
OPENAI_MODEL=baidu/ernie-5.5-flash-preview:free
OPENAI_FALLBACK_MODELS=particle-ai/particle-1:free,inclusionai/ling-3.2-flash:free
```

A wrong or revoked key skips the backups, since every model would fail the same way. A 403 for one model (for example a model the key isn't allowed to use) moves on to the next one. Once any model's reply is accepted for a night, it is reused on reruns.

Many models, including OpenRouter's free ones, reason before they answer, and that reasoning counts toward the output limit. The default limit is 8000 output tokens and the request timeout is 60 seconds. Set `OPENAI_MAX_OUTPUT_TOKENS` or `OPENAI_TIMEOUT_SECONDS` in `.env` to change them.
