
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CLEANED_FILE = DATA_DIR / "cleaned" / "cleaned_financial_data.csv"
RESULTS_DIR = DATA_DIR / "eda_results"

ANOMALY_FILE = RESULTS_DIR / "anomaly_detection_results.csv"
METRICS_FILE = RESULTS_DIR / "model_evaluation_metrics.csv"
FORECAST_FILE = RESULTS_DIR / "future_financial_forecast.csv"

REPORT_FILE = RESULTS_DIR / "statistical_validation_report.txt"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

report = []

def add(message=""):
    print(message)
    report.append(str(message))


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

add("=" * 65)
add("AI PERSONAL FINANCE ASSISTANT")
add("STATISTICAL VALIDATION")
add("=" * 65)

try:
    df = pd.read_csv(CLEANED_FILE)
    anomalies = pd.read_csv(ANOMALY_FILE)
    metrics = pd.read_csv(METRICS_FILE)
    forecasts = pd.read_csv(FORECAST_FILE)

    add("\nAll required files loaded successfully.")
    add(f"Cleaned dataset: {df.shape}")
    add(f"Anomaly results: {anomalies.shape}")
    add(f"Model metrics: {metrics.shape}")
    add(f"Forecast records: {forecasts.shape}")

except Exception as error:
    add(f"\nERROR loading files: {error}")
    raise


# --------------------------------------------------
# 2. DATA QUALITY VALIDATION
# --------------------------------------------------

add("\n" + "=" * 65)
add("1. DATA QUALITY VALIDATION")
add("=" * 65)

add(f"Total records: {len(df)}")
add(f"Total columns: {len(df.columns)}")
add(f"Missing values: {df.isnull().sum().sum()}")
add(f"Duplicate rows: {df.duplicated().sum()}")

if "date" in df.columns:
    dates = pd.to_datetime(df["date"], errors="coerce")
    add(f"Invalid dates: {dates.isna().sum()}")
    add(f"Date range: {dates.min()} to {dates.max()}")

# Check important numeric columns
numeric_columns = [
    "monthly_income",
    "monthly_expense_total",
    "actual_savings",
    "savings_rate",
    "debt_to_income_ratio",
    "credit_score"
]

for column in numeric_columns:
    if column in df.columns:
        add(f"{column}: {df[column].notna().sum()} valid values")


# --------------------------------------------------
# 3. FINANCIAL CONSISTENCY VALIDATION
# --------------------------------------------------

add("\n" + "=" * 65)
add("2. FINANCIAL CONSISTENCY")
add("=" * 65)

required = [
    "monthly_income",
    "monthly_expense_total",
    "actual_savings"
]

if all(column in df.columns for column in required):

    df["calculated_net_savings"] = (
        df["monthly_income"] - df["monthly_expense_total"]
    )

    df["savings_difference"] = (
        df["actual_savings"] - df["calculated_net_savings"]
    )

    income_mean = df["monthly_income"].mean()
    expense_mean = df["monthly_expense_total"].mean()
    actual_savings_mean = df["actual_savings"].mean()
    calculated_savings_mean = df["calculated_net_savings"].mean()

    add(f"Average income: {income_mean:.2f}")
    add(f"Average expenses: {expense_mean:.2f}")
    add(f"Average actual savings: {actual_savings_mean:.2f}")
    add(f"Average income minus expenses: {calculated_savings_mean:.2f}")

    add(
        "Difference between actual and calculated average savings: "
        f"{actual_savings_mean - calculated_savings_mean:.2f}"
    )

    tolerance = 1.0
    matching_records = (
        df["savings_difference"].abs() <= tolerance
    ).sum()

    add(
        f"Records where savings match income minus expenses "
        f"(within ₹{tolerance:.0f}): {matching_records}"
    )

    add(
        f"Records with a difference greater than ₹{tolerance:.0f}: "
        f"{len(df) - matching_records}"
    )

    add(
        "NOTE: A difference does not automatically mean an error. "
        "Actual savings may use a different calculation or include "
        "other financial components. Verify the dataset definition."
    )


# --------------------------------------------------
# 4. CATEGORY ANALYSIS
# --------------------------------------------------

add("\n" + "=" * 65)
add("3. CATEGORY VALIDATION")
add("=" * 65)

if "category" in df.columns:

    category_counts = df["category"].value_counts()

    add(f"Number of categories: {df['category'].nunique()}")
    add(f"Total categorized records: {category_counts.sum()}")

    add("\nCategory record counts:")

    for category, count in category_counts.items():
        add(f"{category}: {count}")

    add(
        "\nInterpretation: These figures represent record frequency, "
        "not total money spent in each category."
    )


# --------------------------------------------------
# 5. ANOMALY VALIDATION
# --------------------------------------------------

add("\n" + "=" * 65)
add("4. ANOMALY DETECTION VALIDATION")
add("=" * 65)

if "anomaly_label" in anomalies.columns:

    anomaly_counts = anomalies["anomaly_label"].value_counts()

    for label, count in anomaly_counts.items():
        percentage = count / len(anomalies) * 100
        add(f"{label}: {count} ({percentage:.2f}%)")

    add(
        "\nIMPORTANT: Potential anomalies are unusual financial "
        "records identified by the algorithm. They are not confirmed "
        "fraud cases."
    )

if len(df) != len(anomalies):
    add("WARNING: Cleaned data and anomaly result row counts differ.")
else:
    add("Anomaly result row count matches cleaned dataset.")


# --------------------------------------------------
# 6. PREDICTIVE MODEL VALIDATION
# --------------------------------------------------

add("\n" + "=" * 65)
add("5. PREDICTIVE MODEL VALIDATION")
add("=" * 65)

required_metrics = {"target", "model", "MAE", "RMSE", "R2"}

if required_metrics.issubset(metrics.columns):

    for target in metrics["target"].dropna().unique():

        target_metrics = metrics[metrics["target"] == target]
        best_index = target_metrics["MAE"].idxmin()
        best = target_metrics.loc[best_index]

        add(f"\nTarget: {target}")
        add(f"Best model by MAE: {best['model']}")
        add(f"MAE: {best['MAE']:.2f}")
        add(f"RMSE: {best['RMSE']:.2f}")
        add(f"R2: {best['R2']:.4f}")

        if best["R2"] < 0:
            add(
                "Interpretation: Negative R2 indicates that this "
                "model did not outperform the test-set mean predictor "
                "under the R2 metric."
            )
        elif best["R2"] < 0.30:
            add(
                "Interpretation: The model explains only a limited "
                "amount of variation."
            )
        else:
            add(
                "Interpretation: The model shows some explanatory "
                "performance on the test data."
            )

else:
    add("WARNING: Expected model evaluation columns are missing.")


# --------------------------------------------------
# 7. FORECAST VALIDATION
# --------------------------------------------------

add("\n" + "=" * 65)
add("6. FUTURE FORECAST VALIDATION")
add("=" * 65)

if {"date", "target", "forecasted_value"}.issubset(forecasts.columns):

    forecasts["date"] = pd.to_datetime(
        forecasts["date"], errors="coerce"
    )

    add(f"Forecast records: {len(forecasts)}")
    add(f"Invalid forecast dates: {forecasts['date'].isna().sum()}")
    add(f"Missing forecast values: {forecasts['forecasted_value'].isna().sum()}")

    add("\nForecast date range:")
    add(f"{forecasts['date'].min()} to {forecasts['date'].max()}")

    for target in forecasts["target"].dropna().unique():
        count = (forecasts["target"] == target).sum()
        add(f"{target}: {count} forecast records")

    add(
        "\nNOTE: These are experimental projections based on the "
        "historical dataset, not live financial forecasts."
    )

else:
    add("WARNING: Expected forecast columns are missing.")


# --------------------------------------------------
# 8. FINAL VALIDATION SUMMARY
# --------------------------------------------------

add("\n" + "=" * 65)
add("7. FINAL VALIDATION SUMMARY")
add("=" * 65)

checks = {
    "Cleaned dataset has 3000 records": len(df) == 3000,
    "No missing values": df.isnull().sum().sum() == 0,
    "No duplicate rows": df.duplicated().sum() == 0,
    "Anomaly results match dataset size": len(df) == len(anomalies),
    "Forecast file contains records": len(forecasts) > 0,
    "Model metrics contain records": len(metrics) > 0
}

for description, passed in checks.items():
    status = "PASS" if passed else "CHECK"
    add(f"{status}: {description}")

add("\nValidation completed.")
add("=" * 65)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nValidation report saved to:\n{REPORT_FILE}")
