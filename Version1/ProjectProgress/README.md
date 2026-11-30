# DelayDetectives - Project Progress

November 22, 2026

Our project predicts whether a flight will arrive at least 15 minutes late using 2024 flight data. We have developed data cleaning, exploratory analysis, and a working machine learning pipeline with logistic regression and gradient boosting. We use January-August for training, September-October for validation, and November-December for testing.

We have also added historical delay rates and flight counts for airlines, airports, and routes. These features use earlier training records, with a two-day availability assumption, to avoid using validation or test outcomes as predictors.

The latest comparison used 100,000 training flights and about 1.16 million test flights. Historical features improved average precision from 0.2299 to 0.2347 and F1 from 0.3222 to 0.3244 at validation-selected thresholds. These are small improvements; F1 slightly decreased at the common 0.25 threshold.

**We are currently working on upgrading the prediction formula by improving the model's features and tuning its settings to improve predictions and reduce false alarms.**

## Included code

- `train_model.py`: data cleaning, baseline models, training, and evaluation.
- `historical_features.py`: historical airline, airport, and route features.
- `train_history_model.py`: comparison of models with and without historical features.
- `requirements.txt`: Python dependencies.

## Run

From this folder, using Python 3.12 and the original project's monthly datasets:

```powershell
python -m pip install -r requirements.txt
python train_history_model.py --data-dir ../../Data/2024/raw
```

The raw data is not included in this submission. Adjust `--data-dir` if the data is stored elsewhere. The full project retains the exploration scripts, detailed results, and 20 passing automated tests.
