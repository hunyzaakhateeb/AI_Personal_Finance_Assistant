
import os
import warnings
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ============================================================
# AI PERSONAL FINANCE ASSISTANT
# STATISTICAL PRESENTATION DASHBOARD
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEANED_FILE = os.path.join(
    BASE_DIR, "data", "cleaned", "cleaned_financial_data.csv"
)

EDA_DIR = os.path.join(BASE_DIR, "data", "eda_results")

AGGREGATED_FILE = os.path.join(
    EDA_DIR, "aggregated_financial_timeseries.csv"
)

ANOMALY_FILE = os.path.join(
    EDA_DIR, "anomaly_detection_results.csv"
)

METRICS_FILE = os.path.join(
    EDA_DIR, "model_evaluation_metrics.csv"
)

FORECAST_FILE = os.path.join(
    EDA_DIR, "future_financial_forecast.csv"
)

DASHBOARD_FILE = os.path.join(
    EDA_DIR, "financial_performance_dashboard.png"
)

REPORT_FILE = os.path.join(
    EDA_DIR, "statistical_insights_report.txt"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_csv(file_path, file_description):
    """Load a CSV file and report a useful error if unavailable."""

    if not os.path.exists(file_path):
        print(f"WARNING: {file_description} not found:")
        print(file_path)
        return None

    try:
        data = pd.read_csv(file_path)
        print(f"Loaded: {file_description} ({len(data)} rows)")
        return data

    except Exception as error:
        print(f"Could not load {file_description}: {error}")
        return None


def find_column(data, possible_names):
    """Find a column without depending on capitalization."""

    if data is None:
        return None

    columns = {column.lower().strip(): column for column in data.columns}

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    return None


def save_report(lines):
    """Save statistical findings to a text file."""

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print(f"\nStatistical report saved: {REPORT_FILE}")


# ============================================================
# LOAD PROJECT DATA
# ============================================================

print("\n" + "=" * 65)
print("AI PERSONAL FINANCE ASSISTANT")
print("STATISTICAL PRESENTATION")
print("=" * 65)

os.makedirs(EDA_DIR, exist_ok=True)

cleaned_data = load_csv(CLEANED_FILE, "Cleaned financial dataset")
aggregated_data = load_csv(AGGREGATED_FILE, "Aggregated time series")
anomaly_data = load_csv(ANOMALY_FILE, "Anomaly detection results")
metrics_data = load_csv(METRICS_FILE, "Model evaluation metrics")
forecast_data = load_csv(FORECAST_FILE, "Future financial forecasts")

if cleaned_data is None:
    raise FileNotFoundError(
        "Cleaned dataset is missing. Run data_cleaning.py first."
    )


# ============================================================
# 1. FINANCIAL PERFORMANCE SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("1. FINANCIAL PERFORMANCE SUMMARY")
print("=" * 65)

financial_columns = [
    "monthly_income",
    "monthly_expense_total",
    "actual_savings",
    "savings_rate",
    "debt_to_income_ratio",
    "credit_score"
]

available_financial_columns = [
    column for column in financial_columns
    if column in cleaned_data.columns
]

financial_summary = cleaned_data[
    available_financial_columns
].describe().round(2)

print(financial_summary)


# ============================================================
# 2. SPENDING CATEGORY ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("2. SPENDING CATEGORY ANALYSIS")
print("=" * 65)

category_column = find_column(
    cleaned_data, ["category", "expense_category"]
)

category_counts = None

if category_column:
    category_counts = cleaned_data[category_column].value_counts()

    print(category_counts)

else:
    print("Category column not available.")


# ============================================================
# 3. ANOMALY ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("3. ANOMALY ANALYSIS")
print("=" * 65)

anomaly_counts = None
anomaly_column = None

if anomaly_data is not None:

    anomaly_column = find_column(
        anomaly_data,
        [
            "anomaly_label",
            "anomaly",
            "anomaly_status",
            "outlier",
            "is_anomaly"
        ]
    )

    if anomaly_column:

        anomaly_counts = anomaly_data[anomaly_column].value_counts()

        print("Anomaly classification:")
        print(anomaly_counts)

        print(
            "\nNote: These are algorithmically identified "
            "potential anomalies, not confirmed fraud cases."
        )

    else:
        print("Anomaly classification column not found.")
        print("Available columns:", list(anomaly_data.columns))

else:
    print("Anomaly results are unavailable.")


# ============================================================
# 4. PREDICTIVE MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 65)
print("4. PREDICTIVE MODEL PERFORMANCE")
print("=" * 65)

if metrics_data is not None:

    print(metrics_data.to_string(index=False))

    print(
        "\nInterpretation:\n"
        "MAE: Average absolute prediction error.\n"
        "RMSE: Prediction error with greater penalty for large errors.\n"
        "R2: Indicates how well the model explains variation in the target.\n"
    )

else:
    print("Model evaluation metrics are unavailable.")


# ============================================================
# 5. FUTURE FORECAST SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("5. FUTURE FINANCIAL FORECAST")
print("=" * 65)

if forecast_data is not None:
    print(forecast_data.to_string(index=False))

    print(
        "\nNote: These forecasts are experimental projections "
        "based on the historical dataset. They are not live "
        "financial predictions."
    )

else:
    print("Future forecast file is unavailable.")


# ============================================================
# 6. CREATE STATISTICAL DASHBOARD
# ============================================================

print("\n" + "=" * 65)
print("6. GENERATING STATISTICAL DASHBOARD")
print("=" * 65)

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

fig.suptitle(
    "AI PERSONAL FINANCE ASSISTANT\n"
    "STATISTICAL PERFORMANCE DASHBOARD",
    fontsize=17,
    fontweight="bold"
)


# ------------------------------------------------------------
# CHART 1: INCOME, EXPENSES AND SAVINGS TREND
# ------------------------------------------------------------

ax = axes[0, 0]

if aggregated_data is not None:

    date_column = find_column(
        aggregated_data, ["date", "month", "period"]
    )

    trend_columns = [
        "monthly_income",
        "monthly_expense_total",
        "actual_savings"
    ]

    available_trends = [
        column for column in trend_columns
        if column in aggregated_data.columns
    ]

    if date_column and available_trends:

        plot_data = aggregated_data.copy()

        plot_data[date_column] = pd.to_datetime(
            plot_data[date_column], errors="coerce"
        )

        plot_data = plot_data.sort_values(date_column)

        for column in available_trends:
            ax.plot(
                plot_data[date_column],
                plot_data[column],
                marker="o",
                markersize=3,
                linewidth=1.8,
                label=column.replace("_", " ").title()
            )

        ax.set_title("Income, Expenses and Savings Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Amount (₹)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=30)

    else:
        ax.text(
            0.5, 0.5,
            "Required trend columns not found",
            ha="center", va="center"
        )
        ax.set_title("Financial Trend")

else:
    ax.text(
        0.5, 0.5,
        "Aggregated time series unavailable",
        ha="center", va="center"
    )
    ax.set_title("Financial Trend")


# ------------------------------------------------------------
# CHART 2: SPENDING CATEGORY DISTRIBUTION
# ------------------------------------------------------------

ax = axes[0, 1]

if category_counts is not None and not category_counts.empty:

    category_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Records by Spending Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Records")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.3)

else:
    ax.text(
        0.5, 0.5,
        "Category data unavailable",
        ha="center", va="center"
    )
    ax.set_title("Spending Category Distribution")


# ------------------------------------------------------------
# CHART 3: ANOMALY DISTRIBUTION
# ------------------------------------------------------------

ax = axes[1, 0]

if anomaly_counts is not None and not anomaly_counts.empty:

    anomaly_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Anomaly Detection Distribution")
    ax.set_xlabel("Classification")
    ax.set_ylabel("Number of Records")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

else:
    ax.text(
        0.5, 0.5,
        "Anomaly classification unavailable",
        ha="center", va="center"
    )
    ax.set_title("Anomaly Detection")


# ------------------------------------------------------------
# CHART 4: MODEL PERFORMANCE - MAE
# ------------------------------------------------------------

ax = axes[1, 1]

if metrics_data is not None:

    model_column = find_column(
        metrics_data,
        ["model", "model_name", "algorithm"]
    )

    target_column = find_column(
        metrics_data,
        ["target", "target_variable", "variable"]
    )

    mae_column = find_column(
        metrics_data,
        ["mae", "mean_absolute_error"]
    )

    if model_column and mae_column:

        plot_metrics = metrics_data.copy()

        plot_metrics[mae_column] = pd.to_numeric(
            plot_metrics[mae_column], errors="coerce"
        )

        if target_column:

            plot_metrics["comparison_label"] = (
                plot_metrics[target_column].astype(str)
                + " - "
                + plot_metrics[model_column].astype(str)
            )

        else:
            plot_metrics["comparison_label"] = (
                plot_metrics[model_column].astype(str)
            )

        plot_metrics = plot_metrics.dropna(
            subset=[mae_column]
        )

        if not plot_metrics.empty:

            ax.bar(
                plot_metrics["comparison_label"],
                plot_metrics[mae_column]
            )

            ax.set_title("Predictive Model Comparison (MAE)")
            ax.set_xlabel("Target and Model")
            ax.set_ylabel("Mean Absolute Error")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.3)

        else:
            ax.text(
                0.5, 0.5,
                "MAE values unavailable",
                ha="center", va="center"
            )

    else:
        ax.text(
            0.5, 0.5,
            "Model or MAE column not found",
            ha="center", va="center"
        )

    ax.set_title("Predictive Model Performance")

else:
    ax.text(
        0.5, 0.5,
        "Model evaluation unavailable",
        ha="center", va="center"
    )
    ax.set_title("Predictive Model Performance")


# ============================================================
# SAVE DASHBOARD
# ============================================================

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    DASHBOARD_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nDashboard saved successfully:")
print(DASHBOARD_FILE)


# ============================================================
# 7. GENERATE STATISTICAL INSIGHTS REPORT
# ============================================================

report_lines = []

report_lines.append("=" * 65)
report_lines.append("AI PERSONAL FINANCE ASSISTANT")
report_lines.append("STATISTICAL INSIGHTS REPORT")
report_lines.append("=" * 65)

report_lines.append(
    f"\nTotal cleaned records: {len(cleaned_data)}"
)

report_lines.append(
    f"Total dataset features: {len(cleaned_data.columns)}"
)

report_lines.append("\nFINANCIAL SUMMARY")
report_lines.append("-" * 40)

for column in available_financial_columns:

    mean_value = cleaned_data[column].mean()

    report_lines.append(
        f"Average {column}: {mean_value:.2f}"
    )


if category_counts is not None:

    report_lines.append("\nSPENDING CATEGORY RECORD COUNTS")
    report_lines.append("-" * 40)

    for category, count in category_counts.items():
        report_lines.append(f"{category}: {count}")


if anomaly_counts is not None:

    report_lines.append("\nANOMALY DETECTION")
    report_lines.append("-" * 40)

    for label, count in anomaly_counts.items():
        report_lines.append(f"{label}: {count}")

    report_lines.append(
        "Anomalies are potential unusual records, "
        "not confirmed fraudulent transactions."
    )


if metrics_data is not None:

    report_lines.append("\nPREDICTIVE MODEL EVALUATION")
    report_lines.append("-" * 40)

    report_lines.append(
        metrics_data.to_string(index=False)
    )

    report_lines.append(
        "\nModel performance should be interpreted using "
        "MAE, RMSE and R2 together. Negative R2 values indicate "
        "that the model performs worse than a simple test-set "
        "mean prediction for that target."
    )


if forecast_data is not None:

    report_lines.append("\nFUTURE FINANCIAL FORECAST")
    report_lines.append("-" * 40)

    report_lines.append(
        forecast_data.to_string(index=False)
    )

    report_lines.append(
        "\nForecasts are experimental and based on the historical "
        "dataset period. They do not represent live predictions."
    )


report_lines.append("\nCONCLUSION")
report_lines.append("-" * 40)

report_lines.append(
    "The statistical analysis provides insights into financial "
    "patterns, spending categories, savings behaviour and "
    "potential anomalies. Predictive modelling provides "
    "experimental forecasts of income, expenses and savings. "
    "These analytical outputs will form the foundation for "
    "the AI-powered personal finance assistant."
)

save_report(report_lines)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("STATISTICAL PRESENTATION COMPLETED")
print("=" * 65)

print("\nGenerated outputs:")
print("1. financial_performance_dashboard.png")
print("2. statistical_insights_report.txt")

print("\nNext step: Validate the statistical findings before")
print("integrating the AI/NLP component.")
