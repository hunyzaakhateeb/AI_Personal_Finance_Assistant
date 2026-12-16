"""
AI PERSONAL FINANCE ASSISTANT
ANOMALY DETECTION USING ISOLATION FOREST

Input:
    data/cleaned/cleaned_financial_data.csv

Output:
    data/eda_results/anomaly_detection_results.csv
    data/eda_results/anomaly_detection_summary.txt
"""

from pathlib import Path
import sys

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "cleaned_financial_data.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "eda_results"

OUTPUT_FILE = OUTPUT_DIR / "anomaly_detection_results.csv"

SUMMARY_FILE = OUTPUT_DIR / "anomaly_detection_summary.txt"


# ============================================================
# 2. MODEL SETTINGS
# ============================================================

CONTAMINATION = 0.03
RANDOM_STATE = 42
N_ESTIMATORS = 300


# ============================================================
# 3. SELECT FINANCIAL FEATURES
# ============================================================

CANDIDATE_FEATURES = [
    "monthly_income",
    "monthly_expense_total",
    "savings_rate",
    "budget_goal",
    "credit_score",
    "debt_to_income_ratio",
    "loan_payment",
    "investment_amount",
    "subscription_services",
    "emergency_fund",
    "transaction_count",
    "discretionary_spending",
    "essential_spending",
    "rent_or_mortgage",
    "actual_savings",
    "disposable_income",
    "expense_ratio",
    "investment_ratio",
    "emergency_fund_months"
]


# ============================================================
# 4. LOAD CLEANED DATASET
# ============================================================

def load_dataset():

    print("=" * 65)
    print("AI PERSONAL FINANCE ASSISTANT")
    print("ANOMALY DETECTION")
    print("=" * 65)

    if not INPUT_FILE.exists():

        print("\nERROR: Cleaned dataset not found.")

        print(f"Expected location: {INPUT_FILE}")

        print("\nRun data_cleaning.py first.")

        sys.exit(1)

    df = pd.read_csv(INPUT_FILE)

    if df.empty:

        print("\nERROR: Dataset is empty.")

        sys.exit(1)

    print("\nDATASET LOADED SUCCESSFULLY")

    print("-" * 65)

    print("Number of records:", len(df))

    print("Number of columns:", len(df.columns))

    return df


# ============================================================
# 5. PREPARE FEATURES
# ============================================================

def prepare_features(df):

    available_features = [
        column
        for column in CANDIDATE_FEATURES
        if column in df.columns
    ]

    missing_features = [
        column
        for column in CANDIDATE_FEATURES
        if column not in df.columns
    ]

    if missing_features:

        print("\nFeatures not found:")

        print(", ".join(missing_features))

    if not available_features:

        print("\nERROR: No suitable features found.")

        sys.exit(1)

    X = df[available_features].copy()

    # Convert selected features into numeric values.

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Remove columns containing only missing values.

    all_missing = [
        column
        for column in X.columns
        if X[column].notna().sum() == 0
    ]

    if all_missing:

        print("\nRemoving completely empty features:")

        print(", ".join(all_missing))

        X = X.drop(columns=all_missing)

    # Remove constant features.

    constant_features = [
        column
        for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    if constant_features:

        print("\nRemoving constant features:")

        print(", ".join(constant_features))

        X = X.drop(columns=constant_features)

    if X.empty:

        print("\nERROR: No usable features remain.")

        sys.exit(1)

    # Remove rows where every selected feature is missing.

    unusable_rows = X.isna().all(axis=1)

    if unusable_rows.any():

        print(
            "\nRemoving records with all model features missing:",
            int(unusable_rows.sum())
        )

        X = X.loc[~unusable_rows]

        df = df.loc[~unusable_rows].copy()

    if len(X) < 10:

        print("\nERROR: Not enough usable records.")

        sys.exit(1)

    print("\nMODEL FEATURES")

    print("-" * 65)

    for feature in X.columns:

        print("-", feature)

    print("\nTotal features:", len(X.columns))

    print("Records used:", len(X))

    return df, X


# ============================================================
# 6. ISOLATION FOREST MODEL
# ============================================================

def detect_anomalies(X):

    print("\n" + "=" * 65)

    print("RUNNING ISOLATION FOREST")

    print("=" * 65)

    model = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            ),

            (
                "isolation_forest",

                IsolationForest(

                    n_estimators=N_ESTIMATORS,

                    contamination=CONTAMINATION,

                    random_state=RANDOM_STATE,

                    max_samples="auto"
                )
            )
        ]
    )

    # Train model and predict anomalies.

    predictions = model.fit_predict(X)

    # 1 = Normal
    # -1 = Potential anomaly

    anomaly_flags = (predictions == -1).astype(int)

    # Higher anomaly score means more unusual.

    decision_scores = model.decision_function(X)

    anomaly_scores = -decision_scores

    results = pd.DataFrame(

        {
            "anomaly_flag": anomaly_flags,

            "anomaly_label": [
                "Potential Anomaly" if flag == 1 else "Normal"
                for flag in anomaly_flags
            ],

            "anomaly_score": anomaly_scores,

            "model_decision_score": decision_scores
        },

        index=X.index
    )

    print("\nIsolation Forest executed successfully.")

    return results


# ============================================================
# 7. SAVE RESULTS
# ============================================================

def save_results(df, model_results, X):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    final_results = df.copy()

    # Add anomaly detection results.

    for column in model_results.columns:

        final_results[column] = model_results[column]

    # Sort unusual records first.

    final_results = final_results.sort_values(

        by="anomaly_score",

        ascending=False
    )

    # Save complete results.

    final_results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Calculate statistics.

    total_records = len(final_results)

    anomaly_count = int(
        final_results["anomaly_flag"].sum()
    )

    normal_count = total_records - anomaly_count

    anomaly_percentage = (
        anomaly_count / total_records * 100
        if total_records > 0
        else 0
    )

    # Select useful columns for displaying unusual records.

    top_columns = [

        column

        for column in [

            "date",

            "user_id",

            "monthly_income",

            "monthly_expense_total",

            "actual_savings",

            "savings_rate",

            "debt_to_income_ratio",

            "expense_ratio",

            "anomaly_score"

        ]

        if column in final_results.columns
    ]

    top_anomalies = final_results[
        final_results["anomaly_flag"] == 1
    ].head(10)

    # ========================================================
    # 8. GENERATE SUMMARY REPORT
    # ========================================================

    summary_lines = [

        "AI PERSONAL FINANCE ASSISTANT",

        "ANOMALY DETECTION SUMMARY",

        "=" * 65,

        "",

        "Algorithm: Isolation Forest",

        f"Records analysed: {total_records}",

        f"Features used: {len(X.columns)}",

        f"Features: {', '.join(X.columns)}",

        f"Contamination setting: {CONTAMINATION}",

        f"Number of trees: {N_ESTIMATORS}",

        "",

        "ANOMALY DETECTION RESULTS",

        "-" * 65,

        f"Normal records: {normal_count}",

        f"Potential anomalies: {anomaly_count}",

        f"Potential anomaly percentage: {anomaly_percentage:.2f}%",

        "",

        "TOP 10 MOST UNUSUAL RECORDS",

        "-" * 65
    ]

    if top_anomalies.empty:

        summary_lines.append(
            "No potential anomalies were detected."
        )

    else:

        summary_lines.append(
            top_anomalies[top_columns].to_string(index=False)
        )

    summary_lines.extend([

        "",

        "INTERPRETATION",

        "-" * 65,

        "Isolation Forest identifies records that differ from",

        "the general patterns in the financial dataset.",

        "",

        "A flagged record is a potential anomaly and does not",

        "automatically indicate confirmed fraud.",

        "",

        "A higher anomaly score indicates a more unusual record.",

        "",

        "LIMITATIONS",

        "-" * 65,

        "1. Contamination controls the approximate proportion",

        "   of records flagged by the model.",

        "2. Anomalies require financial context and verification.",

        "3. The actual_savings definition should be validated.",

        "4. Existing fraud_flag was excluded from model training.",

        "",

        f"Detailed results: {OUTPUT_FILE}"

    ])

    summary_text = "\n".join(summary_lines)

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8"
    )

    # ========================================================
    # 9. DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 65)

    print("ANOMALY DETECTION RESULTS")

    print("=" * 65)

    print("Total records analysed:", total_records)

    print("Normal records:", normal_count)

    print("Potential anomalies:", anomaly_count)

    print(
        "Anomaly percentage:",
        f"{anomaly_percentage:.2f}%"
    )

    print("\nTOP 10 MOST UNUSUAL RECORDS")

    print("-" * 65)

    if top_anomalies.empty:

        print("No anomalies detected.")

    else:

        print(
            top_anomalies[top_columns].to_string(index=False)
        )

    print("\nOUTPUT FILES")

    print("-" * 65)

    print("CSV:", OUTPUT_FILE)

    print("Summary:", SUMMARY_FILE)

    print("\nANOMALY DETECTION COMPLETED SUCCESSFULLY!")


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    df = load_dataset()

    df, X = prepare_features(df)

    model_results = detect_anomalies(X)

    save_results(
        df,
        model_results,
        X
    )


if __name__ == "__main__":

    main()