
from pathlib import Path
import pandas as pd

# Folder containing the 2024 flight datasets
DATA_FOLDER = Path(__file__).resolve().parent / "Data" / "raw"

# Find all monthly flight files
files = sorted(DATA_FOLDER.glob("flights_2024_*.csv"))

print("Starting DelayDetectives model preparation...")
print("Monthly datasets found:", len(files))

if len(files) != 12:
    raise FileNotFoundError("Expected 12 monthly flight files.")

# Features known before a flight departs
feature_columns = [
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE"
]

# The value we want to predict
target_column = "ARR_DEL15"

print("\nMODEL FEATURES:")
for feature in feature_columns:
    print("-", feature)

print("\nTARGET:", target_column)

# Check that outcome information is not used as a feature
leakage_columns = ["ARR_DEL15", "CANCELLED", "DIVERTED"]

assert not any(
    column in feature_columns for column in leakage_columns
), "Data leakage detected!"

print("\nFeature leakage check passed!")

# Load January flight data
df = pd.read_csv(files[0])

print("\nOriginal January flights:", len(df))

# Remove cancelled and diverted flights
df = df[
    (df["CANCELLED"] == 0) &
    (df["DIVERTED"] == 0) &
    (df["ARR_DEL15"].notna())
].copy()

print("Flights after cleaning:", len(df))

# Check for missing values in our features
print("\nMissing feature values:")
print(df[feature_columns].isna().sum())

# Check target distribution
print("\nTarget distribution:")
print(df[target_column].value_counts())

# Check missing values across all 12 months
print("\nCHECKING ALL 12 MONTHS:")

for file in files:
    monthly_data = pd.read_csv(
        file,
        usecols=feature_columns + [
            target_column, "CANCELLED", "DIVERTED"
        ]
    )

    monthly_data = monthly_data[
        (monthly_data["CANCELLED"] == 0) &
        (monthly_data["DIVERTED"] == 0) &
        (monthly_data[target_column].notna())
    ]

    missing = monthly_data[feature_columns].isna().sum().sum()

    print(
        f"{file.name}: "
        f"{len(monthly_data):,} flights, "
        f"{missing:,} missing feature values"
    )

# Chronological train-validation-test split
print("\nCREATING DATASET SPLITS:")

train_files = files[:8]
validation_files = files[8:10]
test_files = files[10:12]

print("\nTraining months:")
for file in train_files:
    print(file.name)

print("\nValidation months:")
for file in validation_files:
    print(file.name)

print("\nTesting months:")
for file in test_files:
    print(file.name)

# Ensure no monthly file appears in multiple splits
assert set(train_files).isdisjoint(validation_files)
assert set(train_files).isdisjoint(test_files)
assert set(validation_files).isdisjoint(test_files)

print("\nChronological split check passed!")

# Separate categorical and numerical features
categorical_features = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID"
]

numerical_features = [
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE"
]

# Check that every feature is accounted for
assert set(categorical_features + numerical_features) == set(feature_columns)

print("\nFEATURE TYPES:")

print("\nCategorical features:")
for feature in categorical_features:
    print("-", feature)

print("\nNumerical features:")
for feature in numerical_features:
    print("-", feature)

print("\nFeature type check passed!")

# Load and clean training data
print("\nLOADING TRAINING DATA:")

training_months = []

for file in train_files:
    monthly_data = pd.read_csv(
        file,
        usecols=feature_columns + [
            target_column, "CANCELLED", "DIVERTED"
        ]
    )

    # Keep completed, non-diverted flights with valid labels
    monthly_data = monthly_data[
        (monthly_data["CANCELLED"] == 0) &
        (monthly_data["DIVERTED"] == 0) &
        (monthly_data[target_column].notna())
    ].copy()

    # Keep only model features and target
    monthly_data = monthly_data[
        feature_columns + [target_column]
    ]

    training_months.append(monthly_data)

    print(f"Loaded {file.name}: {len(monthly_data):,} flights")

# Combine January-August
train_df = pd.concat(training_months, ignore_index=True)

# Separate predictors from the target
X_train = train_df[feature_columns]
y_train = train_df[target_column].astype(int)

print("\nTRAINING DATA SUMMARY:")
print("Training flights:", f"{len(X_train):,}")
print("Number of features:", X_train.shape[1])

print("\nTraining target distribution:")
print(y_train.value_counts())

# Check for leakage
assert target_column not in X_train.columns
assert "CANCELLED" not in X_train.columns
assert "DIVERTED" not in X_train.columns

print("\nTraining feature leakage check passed!")

# Convert scheduled times into minutes after midnight
print("\nCONVERTING SCHEDULED TIMES:")

def convert_time_to_minutes(time_value):
    hours = time_value // 100
    minutes = time_value % 100
    return hours * 60 + minutes

# Check for invalid HHMM values
for column in ["CRS_DEP_TIME", "CRS_ARR_TIME"]:
    times = X_train[column]

    invalid = (
        (times < 0) |
        (times > 2400) |
        ((times % 100) >= 60) |
        ((times == 2400) & (times % 100 != 0))
    )

    print(f"{column} invalid values: {invalid.sum()}")

# Make a copy so the original training data remains unchanged
X_train = X_train.copy()

X_train["DEP_MINUTES"] = convert_time_to_minutes(
    X_train["CRS_DEP_TIME"]
)

X_train["ARR_MINUTES"] = convert_time_to_minutes(
    X_train["CRS_ARR_TIME"]
)

# Remove original HHMM columns
X_train = X_train.drop(
    columns=["CRS_DEP_TIME", "CRS_ARR_TIME"]
)

print("\nConverted time examples:")
print(X_train[["DEP_MINUTES", "ARR_MINUTES"]].head())

print("\nUpdated number of features:", X_train.shape[1])

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Update numerical features after time conversion
numerical_features = [
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "DEP_MINUTES",
    "ARR_MINUTES"
]

# Create preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

print("\nPREPROCESSING CONFIGURATION:")
print("Categorical features:", categorical_features)
print("Numerical features:", numerical_features)

print("\nPreprocessor created successfully!")

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Create our baseline machine learning model

baseline_model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                solver="lbfgs"
            )
        )
    ]
)



print("\nBASELINE MODEL:")
print("Algorithm: Logistic Regression")
print("Preprocessing: One-Hot Encoding + Standard Scaling")
print("Model pipeline created successfully!")

# Train our first Logistic Regression model
print("\nTRAINING BASELINE MODEL:")

# Select 100,000 flights from training data only
X_sample = X_train.sample(
    n=100000,
    random_state=42
)

# Get the correct labels for those same flights
y_sample = y_train.loc[X_sample.index]

print("Training sample size:", len(X_sample))

# Train the complete pipeline
baseline_model.fit(X_sample, y_sample)

print("\nLogistic Regression training completed!")
print("Our first model is trained!")

# Load validation data
print("\nLOADING VALIDATION DATA:")

validation_months = []

for file in validation_files:
    monthly_data = pd.read_csv(
        file,
        usecols=feature_columns + [
            target_column, "CANCELLED", "DIVERTED"
        ]
    )

    monthly_data = monthly_data[
        (monthly_data["CANCELLED"] == 0) &
        (monthly_data["DIVERTED"] == 0) &
        (monthly_data[target_column].notna())
    ].copy()

    monthly_data = monthly_data[
        feature_columns + [target_column]
    ]

    validation_months.append(monthly_data)

    print(f"Loaded {file.name}: {len(monthly_data):,} flights")

validation_df = pd.concat(
    validation_months,
    ignore_index=True
)

X_val = validation_df[feature_columns].copy()
y_val = validation_df[target_column].astype(int)

print("\nValidation flights:", f"{len(X_val):,}")

# Apply the same time conversion as training
X_val["DEP_MINUTES"] = convert_time_to_minutes(
    X_val["CRS_DEP_TIME"]
)

X_val["ARR_MINUTES"] = convert_time_to_minutes(
    X_val["CRS_ARR_TIME"]
)

X_val = X_val.drop(
    columns=["CRS_DEP_TIME", "CRS_ARR_TIME"]
)

# Confirm training and validation have identical features
assert list(X_train.columns) == list(X_val.columns)

print("Validation feature check passed!")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("\nEVALUATING LOGISTIC REGRESSION:")

# Predict flight delays on validation data
y_pred = baseline_model.predict(X_val)

# Calculate performance metrics
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred, zero_division=0)
recall = recall_score(y_val, y_pred, zero_division=0)
f1 = f1_score(y_val, y_pred, zero_division=0)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_val, y_pred))

# Compare against always predicting no delay
majority_accuracy = (y_val == 0).mean()

print("\nMAJORITY-CLASS BASELINE:")
print(f"Always predict no delay: {majority_accuracy:.4f}")

# Evaluate different classification thresholds
print("\nTESTING CLASSIFICATION THRESHOLDS:")

# Get predicted probabilities of a delay
y_prob = baseline_model.predict_proba(X_val)[:, 1]

thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

for threshold in thresholds:
    predictions = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

# Save baseline model evaluation results
print("\nSAVING BASELINE RESULTS:")

baseline_results = pd.DataFrame({
    "Model": ["Logistic Regression"],
    "Training Samples": [len(X_sample)],
    "Threshold": [0.30],
    "Precision": [precision_score(
        y_val, (y_prob >= 0.30).astype(int),
        zero_division=0
    )],
    "Recall": [recall_score(
        y_val, (y_prob >= 0.30).astype(int),
        zero_division=0
    )],
    "F1": [f1_score(
        y_val, (y_prob >= 0.30).astype(int),
        zero_division=0
    )]
})

baseline_results.to_csv(
    "baseline_results.csv",
    index=False
)

print(baseline_results)
print("\nBaseline results saved successfully!")


from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingClassifier


# Create preprocessing for our tree-based model

tree_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            ),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# Create improved model pipeline
improved_model = Pipeline(
    steps=[
        ("preprocessing", tree_preprocessor),
        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=31,
                learning_rate=0.1,
                random_state=42
            )
        )
    ]
)

print("\nIMPROVED MODEL:")
print("Algorithm: Histogram Gradient Boosting")
print("Improved model pipeline created successfully!")


# Train the improved model
print("\nTRAINING IMPROVED MODEL:")

X_tree_sample = X_train.sample(
    n=100000,
    random_state=42
)


y_tree_sample = y_train.loc[X_tree_sample.index]

print("Training sample size:", len(X_tree_sample))

improved_model.fit(X_tree_sample, y_tree_sample)

print("\nHistogram Gradient Boosting training completed!")
print("Our improved model is trained!")

# Evaluate improved model
print("\nEVALUATING IMPROVED MODEL:")

# Get probabilities for delayed flights
tree_prob = improved_model.predict_proba(X_val)[:, 1]

# Test different thresholds
thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

for threshold in thresholds:
    tree_predictions = (tree_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, tree_predictions, zero_division=0
    )
    recall = recall_score(
        y_val, tree_predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, tree_predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

# Save improved model results
print("\nSAVING IMPROVED MODEL RESULTS:")

best_tree_threshold = 0.25
best_tree_predictions = (
    tree_prob >= best_tree_threshold
).astype(int)

improved_results = pd.DataFrame({
    "Model": ["Histogram Gradient Boosting"],
    "Training Samples": [len(X_tree_sample)],
    "Threshold": [best_tree_threshold],
    "Precision": [precision_score(
        y_val, best_tree_predictions, zero_division=0
    )],
    "Recall": [recall_score(
        y_val, best_tree_predictions, zero_division=0
    )],
    "F1": [f1_score(
        y_val, best_tree_predictions, zero_division=0
    )]
})

# Combine both models into one comparison file
comparison_results = pd.concat(
    [baseline_results, improved_results],
    ignore_index=True
)

comparison_results.to_csv(
    "model_comparison.csv",
    index=False
)

print(comparison_results)
print("\nModel comparison saved successfully!")

# Load final test data
print("\nLOADING FINAL TEST DATA:")

test_data = []

for file in test_files:
    df = pd.read_csv(
        file,
        
usecols=feature_columns + ["ARR_DEL15", "CANCELLED", "DIVERTED"]
    )

    df = df[
        (df["CANCELLED"] == 0) &
        (df["DIVERTED"] == 0) &
        (df["ARR_DEL15"].notna())
    ]

    test_data.append(df)
    print(f"Loaded {file.name}: {len(df):,} flights")

test_df = pd.concat(test_data, ignore_index=True)

print("\nTotal test flights:", len(test_df))

# Prepare final test features
print("\nPREPARING FINAL TEST FEATURES:")

X_test = test_df[feature_columns].copy()
y_test = test_df["ARR_DEL15"]

# Convert scheduled times into minutes
for column, new_column in [
    ("CRS_DEP_TIME", "DEP_MINUTES"),
    ("CRS_ARR_TIME", "ARR_MINUTES")
]:
    time_value = X_test[column].astype(int)

    hours = time_value // 100
    minutes = time_value % 100

    X_test[new_column] = hours * 60 + minutes

# Remove original time columns
X_test = X_test.drop(
    columns=["CRS_DEP_TIME", "CRS_ARR_TIME"]
)

# Check that test features match training features
assert list(X_test.columns) == list(X_train.columns)

print("Test features prepared successfully!")
print("Test samples:", len(X_test))
print("Number of features:", X_test.shape[1])

# Final evaluation on untouched test data
print("\nFINAL TEST EVALUATION:")

# Predict in batches to reduce memory usage
test_probabilities = []

for start in range(0, len(X_test), 5000):
    batch = X_test.iloc[start:start + 5000]
    probabilities = improved_model.predict_proba(batch)[:, 1]
    test_probabilities.extend(probabilities)

# Use the threshold selected on validation data
final_predictions = (
    pd.Series(test_probabilities) >= 0.25
).astype(int)

# Calculate final metrics
test_accuracy = accuracy_score(y_test, final_predictions)
test_precision = precision_score(
    y_test, final_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, final_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, final_predictions, zero_division=0
)

print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1-score:", round(test_f1, 4))

print("\nFINAL CONFUSION MATRIX:")
print(confusion_matrix(y_test, final_predictions))

# Save final test results
print("\nSAVING FINAL TEST RESULTS:")

final_test_results = pd.DataFrame({
    "Model": ["Histogram Gradient Boosting"],
    "Test Samples": [len(X_test)],
    "Threshold": [0.25],
    "Accuracy": [test_accuracy],
    "Precision": [test_precision],
    "Recall": [test_recall],
    "F1": [test_f1]
})

final_test_results.to_csv(
    "final_test_results.csv",
    index=False
)

print(final_test_results)
print("\nFinal test results saved successfully!")
