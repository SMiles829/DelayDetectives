# DelayDetectives
Our project aims to predict whether a flight will be delayed using machine learning techniques. We plan to analyze flight data from 2024, identify factors that contribute to delays, and compare different classification models to determine which provides the most accurate predictions.

The code, tests, and results for Version1 are archived here. Commands below
run from this folder; the shared datasets are in `../Data/2024/` and the Python
environment is in `../.venv/`.

## Training experiment

The roughly 1.2 million flights in the original `final_test_results.csv` are the
November-December **test set**, not the training pool. January-August contains
4,621,726 cleaned flights. The previous script sampled only 100,000 of them.
`train_model.py` now defaults to a reproducible **500,000-flight training sample**.

Install dependencies and run from PowerShell (with [uv](https://docs.astral.sh/uv/)):

```powershell
cd Version1
uv venv ../.venv --python 3.12
uv pip install --python ../.venv/Scripts/python.exe -r requirements.txt
../.venv/Scripts/python.exe train_model.py
```

The experiment keeps the same ten pre-departure predictors, cleaning rules and
one-hot encoding so that changing the sample size and model settings can be
evaluated without introducing unrelated new features. Cancelled/diverted flights
and flights without arrival-delay labels are excluded.

- **Training:** January-August; a fixed random seed of 42.
- **Validation:** all cleaned September-October flights, used to select parameters
  and a decision threshold.
- **Test:** all cleaned November-December flights, opened only after the selected
  configuration and thresholds have been saved. There is no subsequent tuning
  or refitting on validation/test data.

A logistic-regression baseline uses the larger sample. A separate gradient-boosting
reference retains the original 100,000-flight sample and model settings. Four
gradient-boosting candidates use the same larger sample:

| Candidate | Maximum iterations | Learning rate | Maximum leaves | Minimum samples per leaf | L2 regularization |
|---|---:|---:|---:|---:|---:|
| Original settings, larger sample | 100 | 0.10 | 31 | 20 | 0 |
| Slower learning | 300 | 0.05 | 31 | 50 | 1 |
| More leaves | 300 | 0.05 | 63 | 50 | 1 |
| More regularization | 300 | 0.05 | 15 | 100 | 10 |

The reference and candidates use early stopping on an internal 10% holdout from
their January-August sample (log loss, patience 10); actual iteration counts are
recorded. This internal holdout never includes the later validation or test months.

Selection uses **validation average precision (AP)** first, with validation F1
as a tiebreaker. AP summarizes the precision-recall curve across thresholds, so a
better score reflects better probability ranking rather than just a threshold
change. Each model's threshold maximizes validation F1; exact ties use the higher
threshold. Accuracy is reported but does not drive selection. Higher F1 does not
guarantee higher precision; inspect both precision and recall before deciding
whether a model's warnings are useful.

Each run writes a new timestamped directory under `results/`:

- `validation_results.csv`: baseline, reference and candidate metrics, parameters,
  fit times, actual iterations and F1 at the common 0.25 threshold.
- `validation_thresholds.csv`: precision, recall, F1 and confusion counts over a
  threshold sweep, including each model's selected threshold.
- `baseline_results.csv`: the new logistic-regression validation results.
- `selection.json`: the configuration/threshold frozen before testing, sample
  counts, split filenames, random seed and scikit-learn version.
- `final_test_results.csv`: reference versus selected model, each at both the
  fixed 0.25 threshold and its validation-selected threshold, including AP,
  precision, recall, F1, accuracy and confusion counts.

Root-level CSVs remain the historical 100,000-sample results. The experiment does
not save fitted model binaries. The held-out test months were already examined in
the original project, so this is a controlled comparison on the existing holdout,
not a claim that those months have never been seen before.

Options:

```powershell
# Choose a different cap or use all January-August flights (0).
../.venv/Scripts/python.exe train_model.py --train-samples 750000
../.venv/Scripts/python.exe train_model.py --train-samples 0

# Explicit output directory must not already exist.
../.venv/Scripts/python.exe train_model.py --output-dir results/my_experiment --threads 4 --batch-size 5000

# Run the automated checks.
../.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Dense one-hot encoding can require several GB of RAM at 500,000 training flights;
using all training flights needs substantially more. Candidates run sequentially,
CPU threads default to four, and validation/test predictions are batched to limit
memory use. The early-stopping split is made on raw rows before sparse encoding
and conversion to dense arrays, avoiding redundant full-size copies inside the
classifier. This requires scikit-learn 1.7 or newer for explicit early-stopping
validation data. Increasing data and tuning parameters are experiments, not guarantees
of better performance.

## Completed experiment (November 20, 2026)

Full results are in [`results/larger_sample_memory_safe/`](results/larger_sample_memory_safe/).
The four-candidate search selected **more regularization**: 300 iterations,
learning rate 0.05, 15 maximum leaves, 100 minimum samples per leaf and L2=10.
Validation AP increased from 0.2089 to 0.2120, but that gain did not carry over to
the 1,156,765 November-December test flights.

At the **same 0.25 decision threshold**:

| Test metric | 100,000-flight reference | Selected 500,000-flight model |
|---|---:|---:|
| Average precision | 0.2344 | 0.2299 |
| Precision | 23.15% | 23.16% |
| Recall | 51.84% | 49.77% |
| F1 | 0.3200 | 0.3161 |
| Accuracy | 60.46% | 61.34% |

Using each model's validation-selected threshold, test F1 was essentially unchanged:
0.32397 for the reference and 0.32418 for the selected model. The selected model
caught more delays at that operating point but also issued more false alarms.
The results do **not** establish a stronger predictor from this sample-size and
parameter experiment. The improved fixed-threshold accuracy came alongside lower
recall and F1. No parameters or thresholds were changed after this test evaluation.

The completed run also verified the memory fix at the full sample size. Nine
automated tests cover chronological isolation, sampling, feature preparation,
threshold selection, batched prediction, and equivalence of the memory-saving
fit to the standard estimator fit.

## Historical-feature experiment

Run the paired feature comparison using the existing data:

```powershell
../.venv/Scripts/python.exe train_history_model.py
```

`historical_features.py` adds eight numeric features: the smoothed historical
delay rate and `log1p` of the historical flight count for each airline, origin
airport, destination airport, and origin-destination route. A group's rate is
`(past delays + 50 * past global rate) / (past flights + 50)`. Unseen groups use
the available global rate; rows with no available history use a fixed 0.20 prior.
These constants are specified before evaluation, not estimated from test data.

Daily aggregates are looked up separately for every flight date. With the default
two-day lag, a January 3 flight can use January 1 outcomes but not January 2 or
January 3 outcomes. This assumes labels become available after two calendar days;
the supplied inputs do not contain publication or actual-arrival timestamps that
would let us verify operational availability. Dates are reconstructed from the
2024 month/day fields. Cancelled and diverted flights remain excluded.

Training features use only earlier January-August records. The fitted history
snapshot is **frozen for validation and testing**: September-December outcomes
never enter any historical predictor. This is a conservative static-history
experiment, not an online system that updates from newly completed flights.
The same availability lag applies to model fitting: the default two-day embargo
excludes August 31 from both the fitting pool and frozen history so that all
training labels are assumed available by the first validation date, September 1.

Both models use the **same 100,000 sampled training flights** and the original
gradient-boosting settings (100 rounds, learning rate 0.1, 31 leaves). One uses
the schedule predictors; the other adds history built from all eligible cleaned
January-August records. Random early stopping is disabled for both: with lagged
target features, a random holdout's earlier outcomes could otherwise be present
in later training rows' features. Fixed rounds avoid that issue. This differs
from the earlier experiment's 90% internal fitting/10% early-stopping split, so
the primary comparison is between the two new paired models.

September-October average precision chooses the winner, with F1 as a tiebreaker;
the schedule-only reference can win. Each threshold is selected on validation
F1. The choices are written to `selection.json` before loading November-December.
The preplanned test comparison reports both models at the common 0.25 threshold
and at their validation-selected thresholds. The existing test months have been
examined in previous experiments and should not be described as a new untouched
test set.

Results go to a fresh `results/history_<timestamp>/` directory, or the new path
specified by `--output-dir`. Other options include `--train-samples`,
`--history-lag-days`, `--smoothing`, `--threads`, and `--batch-size`. Fitted model
binaries are not saved; the runner reproduces the comparison from the raw files.

### Completed historical-feature comparison (November 21, 2026)

Results: [`results/historical_features_embargo/`](results/historical_features_embargo/).
The two-day availability embargo excluded 16,271 August 31 flights, leaving
4,605,455 eligible history records. Both models used the same 100,000-row sample.
Validation selected the model with historical features: AP 0.2119 versus 0.2086.

On 1,156,765 November-December flights, using **each model's threshold selected
on validation data**:

| Test metric | Schedule only | Schedule + history |
|---|---:|---:|
| Average precision (independent of threshold) | 0.2299 | 0.2347 |
| Threshold | 0.2387 | 0.2315 |
| Precision | 22.91% | 23.01% |
| Recall | 54.26% | 54.98% |
| F1 | 0.3222 | 0.3244 |
| Accuracy | 59.02% | 58.89% |

At the **common 0.25 threshold**, history increased precision from 23.19% to
23.43% but reduced recall from 51.18% to 49.52%; F1 fell from 0.3192 to 0.3181.
The ranking improvement in this paired comparison is small, and practical delay
warning performance remains weak. The history model's AP of 0.2347 is also very
close to the earlier experiment's 100,000-flight reference AP of 0.2344; the
experiments differ in sampled training pool and early-stopping policy, so those
earlier numbers are context rather than a controlled feature comparison. This
run does not establish a substantial performance upgrade.

All 20 automated tests pass. Coverage includes date/label isolation, frozen
evaluation history, cold-start smoothing, unseen routes, row alignment, a
randomized comparison against independently calculated history across month
boundaries/leap day, training-label embargo, paired experiment isolation and a
real-estimator end-to-end smoke test. No settings were changed based on the
final test results.
