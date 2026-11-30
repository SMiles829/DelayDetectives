Version2: processed 2025 dataset, chronological evaluation

Active command, from the repository root:
  .venv/Scripts/python.exe Version2/restart_flight_delay.py

Input: Data/2025/processed/flights_2025_sample.csv
  1,200,000 flights, 100,000 per month, 16,800,000 nonmissing numeric values.
  This count includes numeric identifiers, target, and derived calendar/hour fields.
  DataShrinker.py created this cleaned sample from Data/2025/raw/, excluding
  cancellations/diversions and validating labels and departure information.
  The processed file omits exclusion flags; its eligibility is inherited from
  that preprocessing. The current file is preserved and not regenerated.

Splits, with no additional subsampling or date exclusions:
  Training:   all January-August rows       800,000 flights
  Validation: all September-October rows    200,000 flights
  Testing:    all November-December rows    200,000 flights

All training and evaluation data comes from the processed 2025 CSV.

Models:
  Schedule-only histogram gradient boosting, using scheduled flight information.
  Gate-departure histogram gradient boosting and logistic regression, adding
  departure-delay minutes and the 15-minute departure flag.
  Baselines: always on time; predict arrival delay if departure delay >=15 min.
Arrival delay is the target, never a predictor. Scheduled clocks in this CSV
are already minutes after midnight and must not be converted from HHMM again.

Encoders/scalers and classifiers fit only January-August. Validation selects
thresholds by maximum F1 and models by average precision (F1 tiebreaker),
separately for each prediction time. selection.json is saved before test scoring.
The entire processed CSV is read to check its schema and dataset size; reading
it does not use test outcomes for fitting or selection.

This is a retrospective calendar-month comparison including all days of each month. It does not claim a real-time deployment
or establish that every outcome was published by the next month's first day.
The November-December months were examined in prior experiments and must not
be described as a new untouched holdout.

Outputs: fresh Version2/results/2025_processed_<timestamp>/ directories, or a
new directory passed through --output. Existing results are never overwritten.
  selection.json: input/code hashes, split counts, features, choices and caveats
  data_audit.csv: monthly counts and split assignments
  validation_metrics.csv / test_metrics.csv: AP, accuracy, precision, recall,
    F1, warning rate and confusion counts

Options:
  --data PATH       Alternative processed CSV in the same format
  --output PATH     New results directory
  --threads N       CPU limit, defaults to 4

Preprocessing:
  .venv/Scripts/python.exe Version2/DataShrinker.py --output NEW_PATH.csv
The existing default processed file is never overwritten by this command.

Shared code: flight_utils.py contains data preparation, model builders, and metrics.

Checks:
  .venv/Scripts/python.exe -m unittest discover -s Version2/tests -v
