# DelayDetectives: Predicting Flight Arrival Delays

## Team

| Member | ID | Contribution |
|---|---|---|
| Diane Uwimana | jgi23 | Data Preparation and Analysis |
| Seth Lynch | gom20 | Machine Learning Model Development |

## Project objective

This project predicts whether a flight will arrive at least 15 minutes late.
We compare forecasts made from scheduled flight information with predictions
made at gate departure, when the actual departure delay is known. The distinction
matters: a useful prediction before departure has access to less information
than one made after the flight leaves its gate.

On 200,000 November-December test flights, the validation-selected gate-departure
gradient boosting model achieves 91.69% accuracy and 0.8114 F1. Compared with
predicting arrival delay whenever departure is at least 15 minutes late, it
reduces false alarms by 44.8%, but misses more delayed arrivals. Schedule-only
prediction is substantially weaker, demonstrating the difficulty of forecasting
arrival delays from schedule and route information alone.

## Dataset and preparation

We use monthly 2025 flight exports with the fields documented in the
[Bureau of Transportation Statistics Reporting Carrier On-Time Performance table](https://www.transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ).
The table covers reporting carriers' domestic nonstop flights and includes
scheduled and actual times, cancellation/diversion flags, and flight distance.
The target is `ARR_DEL15`, where 1 means an arrival delay of at least 15 minutes.

`DataShrinker.py` creates a reproducible sample of 100,000 eligible flights per
month, using random seed `42 + month`. The final dataset contains 1,200,000 rows
and 16,800,000 nonmissing numeric cells. This count includes airport identifiers,
calendar fields, derived hour fields, and the target; it is not a count of
independent continuous measurements. The model uses 10 schedule features or
12 features when departure information is included.

Preparation excludes cancelled/diverted flights and records missing required
schedule, departure, or arrival-label information. Arrival and departure flags
are checked against their corresponding delay minutes. Dates are checked against
the expected month and year. Scheduled times are converted from HHMM to minutes
after midnight once, during preprocessing. The processed CSV omits the original
exclusion flags, so its eligibility depends on this preparation procedure.

![Monthly arrival-delay rates with training, validation, and test months](results/final/monthly_delay_rates.png)

*Figure 1. Delay rates in the equally sampled months of 2025. Colors show the
chronological split. Each bar represents 100,000 eligible flights.*

Monthly delay rates range from 16.5% in September to 29.0% in July. The test
months differ too: November has a 20.6% delay rate and December 26.8%. These
changes motivate reporting results across time rather than randomly mixing
all months. The graph describes this sample and does not establish the causes
of seasonal differences.

## Experimental design

| Split | Months in 2025 | Flights | Purpose |
|---|---|---:|---|
| Training | January-August | 800,000 | Fit transformers and classifiers |
| Validation | September-October | 200,000 | Choose thresholds and models |
| Test | November-December | 200,000 | Report final comparative performance |

All days of each month are included, with no further subsampling after the
processed file is loaded. No 2024 data or historical aggregate features are used
in Version2. Encoders, scalers, and classifiers fit only January-August rows.

The schedule features are carrier, origin airport, destination airport, month,
day of month, day of week, scheduled departure time, scheduled arrival time,
scheduled duration, and distance. Gate-departure models add departure-delay
minutes and the indicator for departure delay of at least 15 minutes. Arrival
delay minutes and the arrival-delay label are never predictors.

The models and baselines are:

- **Always on time:** predicts no arrival delays and establishes the majority-class baseline.
- **Schedule-only histogram gradient boosting:** uses the 10 schedule features.
- **Departure-delay rule:** predicts an arrival delay when departure delay is at least 15 minutes.
- **Gate-departure histogram gradient boosting:** uses schedule and departure features.
- **Gate-departure logistic regression:** uses the same 12 inputs as gate-departure boosting.

Boosting uses categorical encoding with unknown levels treated as missing and
rare categories grouped, plus native categorical splits. Both boosting models
use 180 iterations, 31 maximum leaves, 100 minimum samples per leaf, learning
rate 0.08, L2 regularization 5.0, no early stopping, and random seed 42.
Logistic regression uses one-hot categorical encoding, standardized numeric
features, and a maximum of 1,000 iterations.

Each learned model's decision threshold maximizes validation F1, with a higher
threshold breaking exact ties. The final model for each prediction setting is
chosen by validation average precision (AP), with F1 as a tiebreaker. AP measures
ranking across thresholds, while F1 summarizes precision and recall at the
chosen threshold. Selection is recorded before test scoring, without refitting
on validation or test data.

## Results

![Test precision, recall, and F1 grouped by prediction time](results/final/model_comparison.png)

*Figure 2. Test performance at validation-selected thresholds. Asterisks identify
models selected using validation AP. The two panels use different information
availability and should be interpreted separately.*

| Prediction setting | Model | AP | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Before departure | Always on time | 0.2368 | 76.33% | 0.0000 | 0.0000 | 0.0000 |
| Before departure | Schedule-only boosting (selected) | 0.3237 | 58.54% | 0.3053 | 0.5890 | 0.4021 |
| Gate departure | Departure-delay rule | 0.6897 | 90.63% | 0.8056 | 0.7964 | 0.8009 |
| Gate departure | Gradient boosting (selected) | 0.8866 | 91.69% | 0.8768 | 0.7550 | 0.8114 |
| Gate departure | Logistic regression | 0.8873 | 91.72% | 0.8718 | 0.7626 | 0.8135 |

There are 47,350 delayed flights among 200,000 test flights (23.675%). Always
predicting on time therefore gives 76.33% accuracy while detecting no delays.
Its precision is reported as zero by convention because it raises no warnings.
The schedule-only model improves AP and F1, but warns on 45.68% of flights and
has only 30.53% precision. Its 58.54% accuracy is lower because threshold selection
optimizes F1 rather than accuracy. It offers some ranking signal but limited
practical precision with the available schedule features.

The gate-departure boosting model was selected because its validation AP was
0.8668, above logistic regression's 0.8624. Logistic regression scores slightly
higher on test AP and F1, but the selected model is not changed after inspecting
the test outcomes. The observed differences do not establish statistical
superiority; no confidence intervals or significance tests were computed.

### What improves over the departure-delay rule?

| Test outcome | Departure-delay rule | Selected gate-departure boosting |
|---|---:|---:|
| Correct delay warnings (true positives) | 37,708 | 35,751 |
| False delay warnings (false positives) | 9,101 | 5,023 |
| Missed delayed arrivals (false negatives) | 9,642 | 11,599 |
| Correct on-time predictions (true negatives) | 143,549 | 147,627 |

Boosting removes 4,078 false alarms (44.8%) while missing 1,957 additional delayed
arrivals. Precision rises from 80.56% to 87.68%, and recall falls from 79.64% to
75.50%. Accuracy increases by 1.06 percentage points and F1 by 0.0104. This is a
tradeoff between fewer unnecessary warnings and detecting more late flights,
not an improvement on every measure. A deployment decision would require the
relative costs of those errors, which this experiment does not estimate.

## Limitations and future work

The November-December months were examined in prior experiments; they are not
a new untouched holdout. These results are a retrospective comparison, and the
monthly exports do not establish that every label was available at the next
month's boundary. Future evaluation should use a genuinely unseen later period
and account for reporting delays.

Equal monthly sampling gives each month equal weight rather than weighting by
actual traffic volume. Cancellation and diversion outcomes are excluded, and
even the schedule-only model is evaluated on the same filtered sample requiring
valid departure information. Results therefore apply to that eligible population,
not all scheduled flights. The numeric-cell count includes identifiers and
derived fields, which should be explicit when interpreting the dataset-size
requirement.

The experiment does not include weather, congestion, aircraft rotation history,
or calibrated uncertainty estimates. Future work could add features available
at each prediction time, examine errors by carrier and airport, and quantify
uncertainty with an approach that respects dependence among flights over time.
Further tuning should use training/validation data rather than the reported
test results.

## Reproducibility and conclusion

The final outputs are in `Version2/results/final/`. `selection.json` records
the input and code hashes, split counts, model settings, selected thresholds,
and chosen models. CSVs contain the full validation/test metrics and monthly
audit. `environment.txt` records the installed package versions. The
[README](../README.md) provides installation, preprocessing, training, testing, and
standalone graph-generation commands.

The final workflow completed on the full processed sample, and all seven
automated tests passed. Tests cover cleaning and label checks, calendar splits,
predictor leakage checks, and classifier/threshold behavior. The figures were
generated from saved CSVs and visually checked.

Departure information provides strong predictive signal in this sample. The
selected model's main benefit over the simple departure-delay rule is higher
precision and fewer false alarms, while schedule-only prediction remains a
more difficult task. Reporting this tradeoff alongside the baselines provides
a clearer assessment than accuracy alone.
