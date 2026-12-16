import re
import sys
from pathlib import Path

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .security import Credentials, RateLimiter, audit, configure_audit, question_text, terminal_login
from .storage import open_financial_csv, protected_path


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "cleaned_financial_data.csv"
)

ANOMALY_PATH = (
    PROJECT_ROOT
    / "data"
    / "eda_results"
    / "anomaly_detection_results.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "eda_results"
)

PROFILE_FORECAST_TARGETS = {
    "monthly_income": "Income",
    "monthly_expense_total": "Expenses",
    "actual_savings": "Savings",
}
MIN_PROFILE_FORECAST_MONTHS = 2
PROFILE_FORECAST_PERIODS = 3


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    with open_financial_csv(DATASET_PATH) as stream:
        df = pd.read_csv(stream)

    if "user_id" not in df.columns:

        raise ValueError(
            "user_id column is missing."
        )

    df["user_id"] = (
        df["user_id"]
        .astype(str)
        .str.strip()
    )

    return df


# ============================================================
# USER IDENTIFICATION
# ============================================================

def load_user_ids(df):

    user_ids = sorted(
        df["user_id"]
        .dropna()
        .unique()
        .tolist()
    )

    if not user_ids:

        raise ValueError(
            "No registered users found."
        )

    return user_ids


# ============================================================
# GET SELECTED USER'S RECORDS
# ============================================================

def get_user_data(
    df,
    user_id
):

    user_df = df[
        df["user_id"] == str(user_id)
    ].copy()

    if user_df.empty:

        raise ValueError(
            f"No financial records found for {user_id}."
        )

    return user_df


# ============================================================
# COMMON CALCULATION FUNCTIONS
# ============================================================

def get_numeric_values(
    df,
    column
):

    if column not in df.columns:

        return pd.Series(
            dtype=float
        )

    return pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()


def get_average(
    df,
    column
):

    values = get_numeric_values(
        df,
        column
    )

    if values.empty:

        return None

    return float(
        values.mean()
    )


def format_money(value):

    if (
        value is None
        or pd.isna(value)
    ):

        return "Not available"

    return f"₹{value:,.2f}"


def parse_record_dates(values):
    dates = pd.to_datetime(values, format="%d-%m-%Y", errors="coerce")
    return dates.fillna(pd.to_datetime(values, format="%Y-%m-%d", errors="coerce"))


def forecast_profile(user_df):
    """Project the mean of a profile's observed months after its last record."""
    targets = list(PROFILE_FORECAST_TARGETS)
    history = user_df.reindex(columns=["date", *targets]).copy()
    history["month"] = parse_record_dates(history["date"]).dt.to_period("M")
    values = history[targets].apply(pd.to_numeric, errors="coerce")
    history[targets] = values.replace([float("inf"), float("-inf")], float("nan"))
    monthly_values = history.groupby("month")[targets].mean().dropna()

    last_month = history["month"].max()
    forecast = {
        "last_month": str(last_month) if pd.notna(last_month) else None,
        "months_used": len(monthly_values),
        "minimum_months": MIN_PROFILE_FORECAST_MONTHS,
        "forecasts": [],
    }
    if len(monthly_values) >= MIN_PROFILE_FORECAST_MONTHS:
        averages = monthly_values.mean()
        forecast_months = pd.period_range(last_month + 1, periods=PROFILE_FORECAST_PERIODS, freq="M")
        forecast["forecasts"] = [
            {"date": str(month), "target": target, "forecasted_value": float(averages[target])}
            for month in forecast_months
            for target in targets
        ]

    return forecast


def describe_profile_forecast(user_df):
    forecast = forecast_profile(user_df)
    months_used = forecast["months_used"]
    if not forecast["forecasts"]:
        return (
            f"A personal forecast needs at least {forecast['minimum_months']} months "
            f"with income, expenses, and savings records. Months available: {months_used}."
        )

    last_month = pd.Period(forecast["last_month"], freq="M").strftime("%B %Y")
    lines = [
        f"Personal forecast for the three months after your last recorded month, {last_month}. "
        f"Each estimate uses the average of your {months_used} recorded months."
    ]
    monthly_values = {}
    for row in forecast["forecasts"]:
        values = monthly_values.setdefault(row["date"], [])
        target = PROFILE_FORECAST_TARGETS[row["target"]]
        values.append(f"{target} {format_money(row['forecasted_value'])}")
    for date, values in monthly_values.items():
        month = pd.Period(date, freq="M").strftime("%B %Y")
        lines.append(f"{month} · " + " · ".join(values))
    lines.append("These estimates are based on your historical records.")
    return "\n".join(lines)


def get_date_range(df):

    if "date" not in df.columns:

        return "Not available"

    dates = parse_record_dates(df["date"]).dropna()

    if dates.empty:

        return "Not available"

    return (
        f"{dates.min().date()} to "
        f"{dates.max().date()}"
    )


# ============================================================
# USER FINANCIAL PROFILE
# ============================================================

def get_financial_profile(
    user_df
):

    return {

        "user_id": str(
            user_df["user_id"].iloc[0]
        ),

        "record_count": len(
            user_df
        ),

        "date_range": get_date_range(
            user_df
        ),

        "average_income": get_average(
            user_df,
            "monthly_income"
        ),

        "average_expenses": get_average(
            user_df,
            "monthly_expense_total"
        ),

        "average_savings": get_average(
            user_df,
            "actual_savings"
        ),

        "average_savings_rate": get_average(
            user_df,
            "savings_rate"
        ),

        "average_emergency_fund": get_average(
            user_df,
            "emergency_fund"
        ),

        "average_emergency_fund_months": get_average(
            user_df,
            "emergency_fund_months"
        ),

        "average_essential_spending": get_average(
            user_df,
            "essential_spending"
        ),

        "average_debt_to_income": get_average(
            user_df,
            "debt_to_income_ratio"
        ),

        "average_loan_payment": get_average(
            user_df,
            "loan_payment"
        ),

        "average_credit_score": get_average(
            user_df,
            "credit_score"
        )
    }


# ============================================================
# CATEGORY DATA
# ============================================================

def get_category_data(
    user_df
):

    if "category" not in user_df.columns:

        return (
            None,
            "Category information unavailable."
        )

    possible_amount_columns = [
        "transaction_amount",
        "expense_amount",
        "transaction_value",
        "amount"
    ]

    amount_column = next(
        (
            column
            for column in possible_amount_columns
            if column in user_df.columns
        ),
        None
    )

    if amount_column:

        category_amounts = (
            user_df.copy()
        )

        category_amounts[
            amount_column
        ] = pd.to_numeric(
            category_amounts[
                amount_column
            ],
            errors="coerce"
        )

        grouped = (
            category_amounts
            .dropna(
                subset=[
                    "category",
                    amount_column
                ]
            )
            .groupby(
                "category"
            )[amount_column]
            .sum()
            .sort_values(
                ascending=False
            )
        )

        return (
            grouped,
            "amount"
        )

    category_counts = (
        user_df["category"]
        .dropna()
        .value_counts()
    )

    return (
        category_counts,
        "count"
    )


# ============================================================
# VISUAL FINANCIAL DASHBOARD
# ============================================================

def show_financial_dashboard(user_df, *, show_charts=True):
    profile = get_financial_profile(user_df)

    user_id = profile[
        "user_id"
    ]

    print("\n" + "=" * 60)
    print("PERSONAL FINANCIAL DASHBOARD")
    print("=" * 60)

    print(
        "User ID:",
        user_id
    )

    print(
        "Financial records:",
        profile["record_count"]
    )

    print(
        "Historical period:",
        profile["date_range"]
    )

    print(
        "\nFINANCIAL SUMMARY"
    )

    print(
        "Average income:",
        format_money(
            profile["average_income"]
        )
    )

    print(
        "Average expenses:",
        format_money(
            profile["average_expenses"]
        )
    )

    print(
        "Average savings:",
        format_money(
            profile["average_savings"]
        )
    )

    print(
        "Emergency fund:",
        format_money(
            profile["average_emergency_fund"]
        )
    )

    if not show_charts:
        return

    import matplotlib.pyplot as plt

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    financial_labels = [
        "Income",
        "Expenses",
        "Savings"
    ]

    financial_values = [
        profile["average_income"],
        profile["average_expenses"],
        profile["average_savings"]
    ]

    valid_financial_data = [
        (label, value)
        for label, value in zip(
            financial_labels,
            financial_values
        )
        if value is not None
    ]

    category_data, category_type = (
        get_category_data(
            user_df
        )
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6)
    )

    fig.suptitle(
        f"Personal Finance Dashboard - User {user_id}",
        fontsize=15,
        fontweight="bold"
    )

    # ========================================================
    # CHART 1: INCOME, EXPENSES AND SAVINGS
    # ========================================================

    if valid_financial_data:

        labels, values = zip(
            *valid_financial_data
        )

        bars = axes[0].bar(
            labels,
            values
        )

        axes[0].set_title(
            "Average Financial Summary"
        )

        axes[0].set_ylabel(
            "Amount (INR)"
        )

        axes[0].grid(
            axis="y",
            alpha=0.3
        )

        for bar, value in zip(
            bars,
            values
        ):

            axes[0].text(
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height(),
                f"₹{value:,.0f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    else:

        axes[0].text(
            0.5,
            0.5,
            "Financial data unavailable",
            ha="center",
            va="center"
        )

    # ========================================================
    # CHART 2: CATEGORY DISTRIBUTION
    # ========================================================

    if (
        category_data is not None
        and not category_data.empty
    ):

        axes[1].pie(
            category_data.values,
            labels=category_data.index,
            autopct="%1.1f%%",
            startangle=90
        )

        if category_type == "amount":

            axes[1].set_title(
                "Category-wise Spending Distribution"
            )

        else:

            axes[1].set_title(
                "Category-wise Record Distribution"
            )

    else:

        axes[1].text(
            0.5,
            0.5,
            "Category data unavailable",
            ha="center",
            va="center"
        )

    plt.tight_layout()

    safe_user_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        user_id
    )

    chart_path = (
        OUTPUT_PATH
        / f"user_{safe_user_id}_dashboard.png"
    )

    if protected_path(DATASET_PATH) == DATASET_PATH:
        plt.savefig(
            chart_path,
            dpi=150,
            bbox_inches="tight"
        )
        print("\nDashboard saved to:", chart_path)

    print(
        "\nOpening financial dashboard..."
    )

    plt.show()

    plt.close(fig)

    if category_type == "count":

        print(
            "\nNote: Category chart represents record counts, "
            "not rupee-wise spending."
        )


# ============================================================
# AFFORDABILITY ANALYSIS
# ============================================================

def analyze_affordability(
    amount,
    profile
):

    if (
        amount is None
        or amount <= 0
    ):

        return {
            "decision": "Insufficient information",
            "reason": (
                "Please provide a valid purchase amount."
            ),
            "saving_period": None
        }

    savings = profile[
        "average_savings"
    ]

    emergency_fund = (
        profile[
            "average_emergency_fund"
        ]
    )

    essential_spending = (
        profile[
            "average_essential_spending"
        ]
    )

    if (
        savings is None
        or emergency_fund is None
        or essential_spending is None
    ):

        return {
            "decision": "Insufficient information",
            "reason": (
                "Some important financial records are missing."
            ),
            "saving_period": None
        }

    if savings <= 0:

        return {
            "decision": "Not recommended",
            "reason": (
                "Historical average savings are not positive. "
                "Review your expenses before making this purchase."
            ),
            "saving_period": None
        }

    saving_period = (
        amount / savings
    )

    minimum_reserve = max(
        0,
        essential_spending * 3
    )

    available_funds = max(
        0,
        emergency_fund - minimum_reserve
    )

    if emergency_fund < minimum_reserve:

        decision = "Not recommended"

        reason = (
            "Your historical emergency fund is below "
            "the estimated three-month essential expense reserve."
        )

    elif amount <= available_funds:

        decision = "Potentially affordable"

        reason = (
            "The historical emergency-fund estimate covers "
            "the purchase while retaining the estimated reserve."
        )

    else:

        decision = "Not recommended"

        reason = (
            "The purchase exceeds the estimated funds available "
            "above your emergency reserve."
        )

    return {
        "decision": decision,
        "reason": reason,
        "saving_period": saving_period,
        "minimum_reserve": minimum_reserve,
        "available_funds": available_funds
    }


# ============================================================
# PYTHON FINANCIAL ANALYSIS
# ============================================================

def analyze_finances(
    intent_result,
    user_df
):

    intent = intent_result.get(
        "intent"
    )

    if intent == "financial_forecast":
        return describe_profile_forecast(user_df)

    profile = get_financial_profile(
        user_df
    )

    result = []

    # ========================================================
    # SPENDING SUMMARY
    # ========================================================

    if intent == "spending_summary":

        result.append(
            "Average monthly expenses: "
            + format_money(
                profile["average_expenses"]
            )
        )

        result.append(
            "Average essential spending: "
            + format_money(
                profile["average_essential_spending"]
            )
        )

        result.append(
            "These values are calculated from "
            "the selected user's historical records."
        )

    # ========================================================
    # SAVINGS SUMMARY
    # ========================================================

    elif intent == "savings_summary":

        result.append(
            "Average savings: "
            + format_money(
                profile["average_savings"]
            )
        )

        result.append(
            "Average savings rate: "
            + (
                f"{profile['average_savings_rate']:.2%}"
                if profile["average_savings_rate"]
                is not None
                else "Not available"
            )
        )

        result.append(
            "These values are calculated from "
            "the selected user's historical records."
        )

    # ========================================================
    # INCOME SUMMARY
    # ========================================================

    elif intent == "income_summary":

        result.append(
            "Average monthly income: "
            + format_money(
                profile["average_income"]
            )
        )

        result.append(
            "This value is calculated from "
            "the selected user's historical records."
        )

    # ========================================================
    # DEBT ANALYSIS
    # ========================================================

    elif intent == "debt_analysis":

        result.append(
            "Average debt-to-income ratio: "
            + (
                f"{profile['average_debt_to_income']:.2%}"
                if profile["average_debt_to_income"]
                is not None
                else "Not available"
            )
        )

        result.append(
            "Average loan payment: "
            + format_money(
                profile["average_loan_payment"]
            )
        )

    # ========================================================
    # CREDIT SCORE ANALYSIS
    # ========================================================

    elif intent == "credit_score_analysis":

        result.append(
            "Average credit score: "
            + (
                f"{profile['average_credit_score']:.0f}"
                if profile["average_credit_score"]
                is not None
                else "Not available"
            )
        )

        result.append(
            "This is an average of the credit-score records "
            "available for the selected user."
        )

    # ========================================================
    # CATEGORY ANALYSIS
    # ========================================================

    elif intent == "category_analysis":

        category_data, category_type = (
            get_category_data(
                user_df
            )
        )

        if (
            category_data is None
            or category_data.empty
        ):

            result.append(
                "Category information unavailable."
            )

        else:

            for category, value in (
                category_data.items()
            ):

                if category_type == "amount":

                    result.append(
                        f"{category}: "
                        f"{format_money(value)}"
                    )

                else:

                    result.append(
                        f"{category}: "
                        f"{int(value)} records"
                    )

            if category_type == "count":

                result.append(
                    "These are record counts, "
                    "not spending amounts."
                )

    # ========================================================
    # ANOMALY SUMMARY
    # ========================================================

    elif intent == "anomaly_summary":

        if not protected_path(ANOMALY_PATH).exists():

            result.append(
                "Anomaly results file not found."
            )

        else:

            with open_financial_csv(ANOMALY_PATH) as stream:
                anomaly_df = pd.read_csv(stream)

            if "user_id" not in anomaly_df.columns:

                result.append(
                    "User-specific anomaly information unavailable."
                )

            else:

                anomaly_df["user_id"] = (
                    anomaly_df["user_id"]
                    .astype(str)
                    .str.strip()
                )

                selected = anomaly_df[
                    anomaly_df["user_id"]
                    == profile["user_id"]
                ]

                if "anomaly_label" in selected.columns:

                    counts = (
                        selected["anomaly_label"]
                        .value_counts()
                    )

                    for label, count in (
                        counts.items()
                    ):

                        result.append(
                            f"{label}: "
                            f"{count} records"
                        )

                    result.append(
                        "Unusual records are not confirmed fraud."
                    )

                else:

                    result.append(
                        "Anomaly label column unavailable."
                    )

    # ========================================================
    # AFFORDABILITY
    # ========================================================

    elif intent == "affordability":

        amount = intent_result.get(
            "amount"
        )

        affordability = analyze_affordability(
            amount,
            profile
        )

        result.append(
            "Purchase amount: "
            + format_money(amount)
        )

        result.append(
            "Average monthly savings: "
            + format_money(
                profile["average_savings"]
            )
        )

        result.append(
            "Emergency fund: "
            + format_money(
                profile["average_emergency_fund"]
            )
        )

        result.append(
            "Decision: "
            + affordability["decision"]
        )

        result.append(
            "Reason: "
            + affordability["reason"]
        )

        if (
            affordability["saving_period"]
            is not None
        ):

            result.append(
                "Estimated saving period: "
                f"{affordability['saving_period']:.1f} months"
            )

        if "minimum_reserve" in affordability:

            result.append(
                "Estimated emergency reserve: "
                + format_money(
                    affordability["minimum_reserve"]
                )
            )

            result.append(
                "Estimated funds above reserve: "
                + format_money(
                    affordability["available_funds"]
                )
            )

        result.append(
            "This uses historical records, "
            "not current bank balances."
        )

    # ========================================================
    # GENERAL FINANCIAL QUESTION
    # ========================================================

    elif intent == "general_financial_question":

        result.append(
            "This question needs a general financial "
            "explanation rather than a calculation "
            "from the dataset."
        )

    # ========================================================
    # UNSUPPORTED
    # ========================================================

    else:

        result.append(
            "This question is currently outside "
            "the supported features."
        )

    return "\n".join(
        result
    )


def display_answer(answer):
    print("\n" + "=" * 60)
    print("YOUR FINANCIAL ANSWER")
    if answer["result"]:
        print(f"\n{answer['result_type']}\n{answer['result']}")
    print(f"\n{answer['explanation_type']}\n{answer['explanation']}")
    for number, source in enumerate(answer["sources"], 1):
        print(f"[{number}] {source['title']} · {source['url']}")
    print("=" * 60)


# ============================================================
# INTERACTIVE FINANCIAL ASSISTANT
# ============================================================

def ask_financial_questions(user_id, df, *, show_charts=True):
    from .response import answer

    limiter = RateLimiter()
    user_df = get_user_data(
        df,
        user_id
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "USER FINANCIAL PROFILE LOADED"
    )

    print(
        "=" * 60
    )

    print(
        "User ID:",
        user_id
    )

    print(
        "Financial records:",
        len(user_df)
    )

    print(
        "Historical period:",
        get_date_range(
            user_df
        )
    )

    # --------------------------------------------------------
    # DISPLAY DASHBOARD
    # --------------------------------------------------------

    show_financial_dashboard(user_df, show_charts=show_charts)

    print(
        "\nYour financial assistant is ready!"
    )

    print(
        "\nExample questions:"
    )

    print(
        "- Can I afford a mobile worth Rs. 50000 next month?"
    )

    print(
        "- What are my average monthly expenses?"
    )

    print(
        "- How much do I save?"
    )

    print(
        "- Show my personal forecast"
    )

    print(
        "- What is my credit score?"
    )

    print(
        "- Which category has the most records?"
    )

    print(
        "- Are there any unusual financial records?"
    )

    # --------------------------------------------------------
    # QUESTION LOOP
    # --------------------------------------------------------

    while True:

        try:

            question = input(
                "\nAsk your financial question: "
            ).strip()

        except (
            KeyboardInterrupt,
            EOFError
        ):

            print(
                "\n\nExiting the assistant..."
            )

            return "exit"

        try:
            question = question_text(question)
        except ValueError as error:
            print(error)
            continue
        if not limiter.allow("terminal", 12):
            audit("rate_limited", "terminal")
            print("Too many questions. Try again in a minute.")
            continue
        try:
            display_answer(answer(question, user_df, channel="terminal"))
        except (OSError, ValueError):
            audit("assistant_failure", "terminal")
            print("The assistant could not answer right now.")

        # ----------------------------------------------------
        # NEXT ACTION MENU
        # ----------------------------------------------------

        while True:

            print(
                "\n" + "-" * 60
            )

            print(
                "WHAT WOULD YOU LIKE TO DO NEXT?"
            )

            print(
                "-" * 60
            )

            print(
                "1. Ask another financial question"
            )

            print(
                "2. Switch user"
            )

            print(
                "0. Exit assistant"
            )

            try:

                choice = input(
                    "\nEnter your choice (1/2/0): "
                ).strip()

            except (
                KeyboardInterrupt,
                EOFError
            ):

                print(
                    "\n\nExiting the assistant..."
                )

                return "exit"

            if choice == "1":

                break

            elif choice == "2":

                return "switch"

            elif choice == "0":

                return "exit"

            else:

                print(
                    "Invalid choice. "
                    "Please enter 1, 2, or 0."
                )


# ============================================================
# MAIN PROGRAM
# ============================================================

def run_terminal(df, *, show_charts=False, access=None):
    configure_audit()
    credentials = access.credentials if access else Credentials()
    limiter = RateLimiter()
    while True:
        selected_user = terminal_login(credentials, limiter)
        if not df["user_id"].eq(selected_user).any():
            audit("access_denied", "terminal")
            print("This profile is unavailable.")
            continue
        action = ask_financial_questions(selected_user, df, show_charts=show_charts)
        if action == "exit":
            print("\nThank you for using AI Personal Finance Assistant!")
            return
        print("\nSwitching user...")


def main():
    try:
        run_terminal(load_dataset(), show_charts=True)
    except (KeyboardInterrupt, EOFError):
        print("\nExiting the assistant...")
    except Exception as error:
        print("\nPROGRAM ERROR:")
        print(error)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()