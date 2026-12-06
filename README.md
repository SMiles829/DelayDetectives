# DelayDetectives

Predicting whether a flight arrives at least 15 minutes late using scheduled
flight information and, separately, information available at gate departure.

**Version2 is the final project.** It compares three classifiers and two
baselines on 1.2 million sampled flights from 2025 using chronological splits.

- [Project report and figures](Version2/REPORT.md)
- [Final results](Version2/results/final)

## Setup

Use Python 3.12. All commands below run from the repository root.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r Version2/requirements.txt
```

For an existing environment managed by uv:

```powershell
uv pip install --python .venv/Scripts/python.exe -r Version2/requirements.txt
```

`Version2/requirements.txt` gives compatible dependency ranges. The final run's exact
installed versions are recorded in `Version2/results/final/environment.txt`.

## Data and preprocessing

Input: `Data/2025/processed/flights_2025_sample.csv`.
The sample contains 1,200,000 flights (100,000 per month) and 16,800,000
nonmissing numeric cells, including identifiers, the target, and derived fields.
These are not 16.8 million independent measurements or continuous features.

The source field definitions are available from the
[BTS Reporting Carrier On-Time Performance table](https://www.transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ).
To rebuild the sample, place January-December 2025 monthly exports in
`Data/2025/raw/`, named `flights_2025_01.csv` through `flights_2025_12.csv`.
Required fields are:

```text
FL_DATE, OP_UNIQUE_CARRIER, ORIGIN_AIRPORT_ID, DEST_AIRPORT_ID,
CRS_DEP_TIME, CRS_ARR_TIME, CRS_ELAPSED_TIME, DISTANCE,
ARR_DEL15, CANCELLED, DIVERTED, DEP_TIME, DEP_DELAY, DEP_DEL15, ARR_DELAY
```

`MONTH`, `DAY_OF_MONTH`, and `DAY_OF_WEEK` are optional source columns; the
preprocessor derives them from `FL_DATE` and checks them if present. It excludes
cancelled/diverted flights and rows with missing required schedule, departure,
or outcome information; checks delay-label consistency; converts scheduled
clocks to minutes after midnight; and samples each month with seed `42 + month`.
The processed file omits exclusion flags, so eligibility comes from preprocessing.

```powershell
.venv/Scripts/python.exe Version2/DataShrinker.py --output Data/2025/processed/flights_2025_rebuilt.csv
```

Existing output files are never overwritten. The preserved sample is sufficient
to reproduce training; raw exports are only needed for preprocessing.

## Train and evaluate

```powershell
.venv/Scripts/python.exe Version2/restart_flight_delay.py
```

| Split | Calendar months in 2025 | Flights |
|---|---|---:|
| Training | January-August | 800,000 |
| Validation | September-October | 200,000 |
| Test | November-December | 200,000 |

The workflow fits schedule-only histogram gradient boosting, gate-departure
histogram gradient boosting, and gate-departure logistic regression. Baselines
are always on time and a departure-delay-at-least-15-minutes rule. Transformers
and classifiers fit only training rows. Thresholds maximize validation F1;
models are selected separately by prediction time using validation average
precision (AP), with F1 as a tiebreaker. Selection is saved before test scoring.
Reading the whole CSV for schema and size checks does not fit models.

Options: `--data PATH`, `--output NEW_DIRECTORY`, and `--threads N` (default 4).
By default, each rerun creates a timestamped directory. For example:

```powershell
.venv/Scripts/python.exe Version2/restart_flight_delay.py --output Version2/results/my_run --threads 4
```

The specified directory must not already exist. The submitted `Version2/results/final`
is the submission snapshot; no run automatically deletes or replaces it.

## Results and graphs

| File in a results directory | Contents |
|---|---|
| `selection.json` | Input/code hashes, features, splits, thresholds, settings, and selection |
| `data_audit.csv` | Monthly flight counts, delayed counts, and split assignments |
| `validation_metrics.csv` | Validation AP, accuracy, precision, recall, F1, warning rates, and confusion counts |
| `test_metrics.csv` | The same metrics for November-December |
| `model_comparison.png` | Test precision, recall, and F1, grouped by prediction time |
| `monthly_delay_rates.png` | Sample delay rates, colored by train/validation/test split |

Training automatically creates both PNG graphs. To redraw them from existing
CSVs without fitting models:

```powershell
.venv/Scripts/python.exe Version2/plot_results.py
.venv/Scripts/python.exe Version2/plot_results.py Version2/results/my_run
```

Figures use a noninteractive Matplotlib backend and save directly to disk.
Fitted model binaries and per-flight prediction scores are not saved.

## Validation and scope

```powershell
.venv/Scripts/python.exe -m unittest discover -s Version2/tests -v
```

Tests cover cleaning, label checks, exact calendar splits, predictor leakage
checks, and basic classifier/threshold behavior. The final graphs are also
visually inspected after the end-to-end run.

This is a retrospective evaluation. November-December were examined in earlier
experiments and are not an untouched holdout. Equal monthly sampling changes
each month's weight relative to traffic volume. Cancelled and diverted flights
are outside the prediction task. Monthly exports do not establish that all
labels were available in real time at the next split boundary.

## Code map

- `Version2/DataShrinker.py`: builds the cleaned monthly sample.
- `Version2/flight_utils.py`: validates raw data, builds models, and calculates metrics.
- `Version2/restart_flight_delay.py`: loads the sample, fits/selects/evaluates, and saves results.
- `Version2/plot_results.py`: renders figures from saved results.
- `Version2/tests/`: automated workflow checks.

## Repository layout

| Location | Purpose |
|---|---|
| `Version2/` | Final code, tests, documentation, and results |
| `Data/2025/processed/flights_2025_sample.csv` | Input required for retraining |
| `Data/2025/raw/` | Monthly exports needed only to rebuild the sample |
| `Version1/` | Archived 2024 experiments and progress work |
| `.venv/` | Local environment; recreate rather than distribute |

If distributing code without data, follow the data preparation
instructions above. The report and graphs can be read without data or Python.

## Team

| Member | ID | Contribution |
|---|---|---|
| Diane Uwimana | jgi23 | Data Preparation and Analysis |
| Seth Lynch | gom20 | Machine Learning Model Development |
