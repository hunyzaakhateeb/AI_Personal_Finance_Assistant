"""
AI PERSONAL FINANCE ASSISTANT
PREDICTIVE MODELLING AND FINANCIAL FORECASTING

Models:
1. Persistence (last observed value) baseline
2. Linear Regression
3. Random Forest Regression

Targets:
- Monthly income
- Monthly expenses
- Actual savings

Outputs:
- Aggregated time-series dataset
- Model evaluation metrics
- Test predictions
- Future forecasts
- Forecast charts
"""

from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SETTINGS
# ============================================================

TARGETS = {
    "monthly_income": "Average Monthly Income",
    "monthly_expense_total": "Average Monthly Expenses",
    "actual_savings": "Average Actual Savings"
}

TEST_SIZE = 12

FORECAST_PERIODS = 3

RANDOM_STATE = 42


# ============================================================
# 3. LOAD DATASET
# ============================================================

def load_dataset():

    print("=" * 65)
    print("AI PERSONAL FINANCE ASSISTANT")
    print("PREDICTIVE MODELLING")
    print("=" * 65)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["date"] + list(TARGETS.keys())

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(subset=["date"])

    print("\nDataset loaded successfully.")

    print("Original records:", len(df))

    return df


# ============================================================
# 4. AGGREGATE DATA BY DATE
# ============================================================

def aggregate_data(df):

    print("\n" + "=" * 65)
    print("TIME SERIES DATA PREPARATION")
    print("=" * 65)

    for column in TARGETS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    time_series = (
        df.groupby("date")[list(TARGETS.keys())]
        .mean()
        .sort_index()
    )

    time_series = time_series.dropna()

    print("\nAggregated dataset created.")

    print("Number of time periods:", len(time_series))

    print("\nAverage financial values:")

    print(
        time_series.describe().round(2)
    )

    time_series.to_csv(
        OUTPUT_DIR / "aggregated_financial_timeseries.csv"
    )

    if len(time_series) <= TEST_SIZE + 10:

        raise ValueError(
            "Not enough time periods for training and testing."
        )

    return time_series


# ============================================================
# 5. CREATE TIME SERIES FEATURES
# ============================================================

def create_features(series):

    data = pd.DataFrame(index=series.index)

    data["lag_1"] = series.shift(1)

    data["lag_2"] = series.shift(2)

    data["lag_3"] = series.shift(3)

    data["rolling_mean_3"] = (
        series.shift(1).rolling(window=3).mean()
    )

    data["rolling_mean_6"] = (
        series.shift(1).rolling(window=6).mean()
    )

    data["time_index"] = np.arange(len(series))

    return data


# ============================================================
# 6. EVALUATE MODELS
# ============================================================

def evaluate_models(series, target_name):

    print("\n" + "=" * 65)

    print("MODEL EVALUATION:", target_name.upper())

    print("=" * 65)

    features = create_features(series)

    dataset = features.copy()

    dataset["target"] = series

    dataset = dataset.dropna()

    X = dataset.drop(columns=["target"])

    y = dataset["target"]

    split_index = len(dataset) - TEST_SIZE

    X_train = X.iloc[:split_index]

    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]

    y_test = y.iloc[split_index:]

    if len(X_train) < 10:

        raise ValueError(
            f"Insufficient training data for {target_name}."
        )

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE
        )

    }

    model_results = []

    predictions = {}

    # --------------------------------------------------------
    # BASELINE MODEL
    # --------------------------------------------------------

    baseline_predictions = []

    for i in range(len(y_test)):

        previous_value = series.loc[
            y_test.index[i] - pd.Timedelta(days=0)
        ] if False else series.iloc[
            series.index.get_loc(y_test.index[i]) - 1
        ]

        baseline_predictions.append(previous_value)

    predictions["Persistence Baseline"] = np.array(
        baseline_predictions
    )

    # --------------------------------------------------------
    # TRAIN AND TEST MACHINE LEARNING MODELS
    # --------------------------------------------------------

    trained_models = {}

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        predictions[model_name] = y_pred

        trained_models[model_name] = model

    # --------------------------------------------------------
    # CALCULATE PERFORMANCE METRICS
    # --------------------------------------------------------

    for model_name, y_pred in predictions.items():

        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                y_pred
            )
        )

        r2 = r2_score(
            y_test,
            y_pred
        )

        model_results.append({

            "target": target_name,

            "model": model_name,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        })

        print(f"\n{model_name}")

        print(f"MAE  : {mae:.2f}")

        print(f"RMSE : {rmse:.2f}")

        print(f"R2   : {r2:.4f}")

    metrics_df = pd.DataFrame(model_results)

    # Select the model with the lowest MAE.

    best_model_name = (
        metrics_df
        .sort_values("MAE")
        .iloc[0]["model"]
    )

    print("\nBest model:", best_model_name)

    if best_model_name == "Persistence Baseline":

        best_model = None

    else:

        best_model = trained_models[best_model_name]

    test_results = pd.DataFrame({

        "date": y_test.index,

        "actual_value": y_test.values,

        "predicted_value": predictions[best_model_name]

    })

    test_results["target"] = target_name

    test_results["model"] = best_model_name

    return (
        metrics_df,
        test_results,
        best_model,
        X.columns.tolist(),
        best_model_name
    )


# ============================================================
# 7. FORECAST FUTURE PERIODS
# ============================================================

def forecast_future(series, best_model, feature_columns):

    future_values = list(series.values)

    forecasts = []

    for step in range(FORECAST_PERIODS):

        if best_model is None:

            # Persistence baseline:
            # Future value equals the latest observed value.

            prediction = future_values[-1]

        else:

            # Build features using only available past values.

            feature_row = {

                "lag_1": future_values[-1],

                "lag_2": future_values[-2],

                "lag_3": future_values[-3],

                "rolling_mean_3": np.mean(
                    future_values[-3:]
                ),

                "rolling_mean_6": np.mean(
                    future_values[-6:]
                ),

                "time_index": len(series) + step

            }

            X_future = pd.DataFrame(
                [feature_row]
            )[feature_columns]

            prediction = best_model.predict(
                X_future
            )[0]

        forecasts.append(float(prediction))

        # Recursive forecasting.

        future_values.append(float(prediction))

    return forecasts


# ============================================================
# 8. GENERATE FORECAST DATES
# ============================================================

def generate_future_dates(last_date):

    inferred_frequency = pd.infer_freq(
        pd.DatetimeIndex(
            pd.to_datetime(
                pd.read_csv(
                    OUTPUT_DIR / "aggregated_financial_timeseries.csv",
                    index_col=0
                ).index
            )
        )
    )

    if inferred_frequency:

        future_dates = pd.date_range(
            start=last_date,
            periods=FORECAST_PERIODS + 1,
            freq=inferred_frequency
        )[1:]

    else:

        # If dates are irregular, use the median observed gap.

        dates = pd.read_datetime if False else None

        future_dates = []

        date_index = pd.to_datetime(
            pd.read_csv(
                OUTPUT_DIR / "aggregated_financial_timeseries.csv",
                index_col=0
            ).index
        )

        gaps = date_index.to_series().diff().dropna()

        median_gap = gaps.median()

        for step in range(1, FORECAST_PERIODS + 1):

            future_dates.append(
                last_date + median_gap * step
            )

    return pd.DatetimeIndex(future_dates)


# ============================================================
# 9. CREATE FORECAST CHARTS
# ============================================================

def create_forecast_chart(
    series,
    future_dates,
    future_predictions,
    target_name,
    display_name
):

    plt.figure(figsize=(12, 6))

    plt.plot(
        series.index,
        series.values,
        marker="o",
        label="Historical Values"
    )

    plt.plot(
        future_dates,
        future_predictions,
        marker="o",
        linestyle="--",
        label="Forecasted Values"
    )

    plt.title(
        f"{display_name} - Historical and Future Forecast"
    )

    plt.xlabel("Date")

    plt.ylabel("Average Amount")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.xticks(rotation=45)

    plt.tight_layout()

    chart_file = (
        OUTPUT_DIR
        / f"{target_name}_forecast.png"
    )

    plt.savefig(
        chart_file,
        dpi=300
    )

    plt.close()

    print("Chart saved:", chart_file)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    df = load_dataset()

    time_series = aggregate_data(df)

    all_metrics = []

    all_test_predictions = []

    all_forecasts = []

    last_date = time_series.index[-1]

    future_dates = generate_future_dates(last_date)

    for target_name, display_name in TARGETS.items():

        series = time_series[target_name]

        (
            metrics,
            test_results,
            best_model,
            feature_columns,
            best_model_name
        ) = evaluate_models(
            series,
            target_name
        )

        all_metrics.append(metrics)

        all_test_predictions.append(test_results)

        future_predictions = forecast_future(
            series,
            best_model,
            feature_columns
        )

        for date, prediction in zip(
            future_dates,
            future_predictions
        ):

            all_forecasts.append({

                "date": date,

                "target": target_name,

                "forecasted_value": prediction,

                "selected_model": best_model_name

            })

        create_forecast_chart(
            series,
            future_dates,
            future_predictions,
            target_name,
            display_name
        )

        print("\nFUTURE FORECAST:", display_name)

        for date, prediction in zip(
            future_dates,
            future_predictions
        ):

            print(
                f"{date.strftime('%Y-%m-%d')} : "
                f"{prediction:.2f}"
            )

    # --------------------------------------------------------
    # SAVE ALL RESULTS
    # --------------------------------------------------------

    final_metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    final_predictions = pd.concat(
        all_test_predictions,
        ignore_index=True
    )

    final_forecasts = pd.DataFrame(
        all_forecasts
    )

    final_metrics.to_csv(
        OUTPUT_DIR / "model_evaluation_metrics.csv",
        index=False
    )

    final_predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    final_forecasts.to_csv(
        OUTPUT_DIR / "future_financial_forecast.csv",
        index=False
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary_file = (
        OUTPUT_DIR
        / "predictive_model_summary.txt"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "AI PERSONAL FINANCE ASSISTANT\n"
        )

        file.write(
            "PREDICTIVE MODELLING SUMMARY\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Total time periods: {len(time_series)}\n"
        )

        file.write(
            f"Training/test split: chronological, "
            f"last {TEST_SIZE} periods held out\n\n"
        )

        file.write("MODEL EVALUATION\n")

        file.write("-" * 65 + "\n")

        file.write(
            final_metrics.to_string(index=False)
        )

        file.write("\n\nFUTURE FORECASTS\n")

        file.write("-" * 65 + "\n")

        file.write(
            final_forecasts.to_string(index=False)
        )

        file.write(
            "\n\nNote: Forecasts are estimates based on "
            "historical patterns, not guaranteed outcomes."
        )

    print("\n" + "=" * 65)

    print("PREDICTIVE MODELLING COMPLETED")

    print("=" * 65)

    print("\nGENERATED FILES")

    print("-" * 65)

    print("aggregated_financial_timeseries.csv")

    print("model_evaluation_metrics.csv")

    print("test_predictions.csv")

    print("future_financial_forecast.csv")

    print("predictive_model_summary.txt")

    print("monthly_income_forecast.png")

    print("monthly_expense_total_forecast.png")

    print("actual_savings_forecast.png")

    print("\nAll files saved inside:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()