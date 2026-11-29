# Stage 4 – Independent Holdout Validation Report

## 1. Objective

The objective of this validation was to independently verify the structural integrity and completeness of the Stage 4 holdout predictions in the MLOps repository.

The validation was performed without modifying the existing source code, datasets, trained models, CI configuration, or original project findings.

## 2. Files Validated

Two CSV files were examined:

| File | Purpose |
|---|---|
| `data/raw/holdout_features.csv` | Holdout input features |
| `predictions/holdout_predictions.csv` | Generated holdout predictions |

### Observed CSV headers

**Holdout features:**
`record_id, date, students_registered, attendance_pct, menu_rating, temp_c, cooked_kg, plate_size_cm, meal, hostel`

**Holdout predictions:**
`record_id, prediction`

## 3. Validation Methodology

Python 3.14.7 and its built-in `csv`, `math`, and `os` modules were used.

The validation command was executed in VS Code PowerShell:

```powershell
$script = @'
import csv
import math
import os

FEATURES = "data/raw/holdout_features.csv"
PREDICTIONS = "predictions/holdout_predictions.csv"
EXPECTED = 250

def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)
    return headers, rows

def check(name, condition):
    print(f"{'PASS' if condition else 'FAIL'}: {name}")

print("STAGE 4 HOLDOUT VALIDATION")
print("=" * 40)

files_exist = os.path.isfile(FEATURES) and os.path.isfile(PREDICTIONS)
check("Both CSV files exist", files_exist)

if not files_exist:
    print("Cannot continue: one or both CSV files are missing.")
    raise SystemExit(1)

fh, features = load_csv(FEATURES)
ph, predictions = load_csv(PREDICTIONS)

check("Feature CSV contains record_id", "record_id" in fh)
check("Prediction CSV contains record_id", "record_id" in ph)
check("Prediction CSV contains prediction", "prediction" in ph)

if "record_id" not in fh or not all(
    x in ph for x in ["record_id", "prediction"]
):
    print("Cannot continue: required columns are missing.")
    raise SystemExit(1)

feature_ids = [r["record_id"] for r in features]
prediction_ids = [r["record_id"] for r in predictions]

check("Feature CSV has exactly 250 rows", len(features) == EXPECTED)
check("Prediction CSV has exactly 250 rows", len(predictions) == EXPECTED)

check("Feature record IDs are non-empty",
      all(x is not None and x.strip() for x in feature_ids))
check("Prediction record IDs are non-empty",
      all(x is not None and x.strip() for x in prediction_ids))

check("Feature record IDs are unique",
      len(feature_ids) == len(set(feature_ids)))
check("Prediction record IDs are unique",
      len(prediction_ids) == len(set(prediction_ids)))

check("Both files contain exactly the same IDs",
      set(feature_ids) == set(prediction_ids))

valid_predictions = True
for row in predictions:
    value = row.get("prediction")
    try:
        number = float(value)
        if not math.isfinite(number):
            valid_predictions = False
    except (ValueError, TypeError):
        valid_predictions = False

check("All predictions are present, numeric and finite",
      valid_predictions)

print("=" * 40)
print("FEATURE ROWS:", len(features))
print("PREDICTION ROWS:", len(predictions))
print("VALIDATION COMPLETE")
'@

$script | py -
```

## 4. Validation Results

The following results were directly observed in the PowerShell terminal.

| Validation check | Result |
|---|---|
| Both CSV files exist | PASS |
| Feature CSV contains `record_id` | PASS |
| Prediction CSV contains `record_id` | PASS |
| Prediction CSV contains `prediction` | PASS |
| Feature CSV contains exactly 250 rows | PASS |
| Prediction CSV contains exactly 250 rows | PASS |
| Feature record IDs are non-empty | PASS |
| Prediction record IDs are non-empty | PASS |
| Feature record IDs are unique | PASS |
| Prediction record IDs are unique | PASS |
| Both files contain exactly the same IDs | PASS |
| All predictions are present, numeric and finite | PASS |

### Observed row counts

- Feature records: 250
- Prediction records: 250

**Overall result:** All 12 validation checks passed.

## 5. Limitations

This validation establishes structural integrity, record-level consistency, and prediction completeness.

However, actual target labels were not available for the holdout dataset.

Therefore, predictive performance could not be independently measured.

The following metrics were not calculated:

- Accuracy
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² score

Passing these checks does not establish that the predictions are accurate or that the model generalizes well to unseen data.

## 6. Conclusion

The independent validation confirmed that both holdout CSV files contain exactly 250 records, have unique and non-empty record IDs, and contain matching record ID sets.

All predictions were present, numeric, and finite.

All 12 structural validation checks passed.

Predictive accuracy remains unverified due to the absence of actual holdout target labels.

## 7. Contribution Scope

This contribution documents independent validation of the existing Stage 4 holdout outputs.

It does not claim implementation of the original Stage 4 pipeline, model training, prediction generation, or changes to the existing MLOps infrastructure.

Only this validation report is intended to be added to the repository:

`reports/holdout_validation.md`