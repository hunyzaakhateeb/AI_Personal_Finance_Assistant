import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "eda_results")

INPUT_FILE = os.path.join(
    CLEANED_DIR,
    "cleaned_financial_data.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD CLEANED DATASET
# ============================================================

print("=" * 60)
print("LOADING CLEANED DATASET")
print("=" * 60)

if not os.path.exists(INPUT_FILE):
    print("\n❌ Cleaned dataset not found:")
    print(INPUT_FILE)
    print("\nRun data_cleaning.py first.")
    exit()

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

print(f"\nDataset shape: {df.shape}")


# ============================================================
# 3. BASIC STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("BASIC FINANCIAL STATISTICS")
print("=" * 60)

print(
    f"\nAverage monthly income: "
    f"₹{df['monthly_income'].mean():,.2f}"
)

print(
    f"Average monthly expense: "
    f"₹{df['monthly_expense_total'].mean():,.2f}"
)

print(
    f"Average actual savings: "
    f"₹{df['actual_savings'].mean():,.2f}"
)

print(
    f"Average savings rate: "
    f"{df['savings_rate'].mean() * 100:.2f}%"
)

print(
    f"Average debt-to-income ratio: "
    f"{df['debt_to_income_ratio'].mean() * 100:.2f}%"
)

print(
    f"Average credit score: "
    f"{df['credit_score'].mean():.2f}"
)


# ============================================================
# 4. CATEGORY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("SPENDING CATEGORY ANALYSIS")
print("=" * 60)

category_counts = df["category"].value_counts()

print("\nTransactions by category:")
print(category_counts)


# ============================================================
# 5. FINANCIAL STRESS ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("FINANCIAL STRESS ANALYSIS")
print("=" * 60)

stress_counts = df["financial_stress_level"].value_counts()

print("\nFinancial stress levels:")
print(stress_counts)


stress_analysis = df.groupby(
    "financial_stress_level"
)[
    [
        "monthly_income",
        "monthly_expense_total",
        "actual_savings",
        "savings_rate"
    ]
].mean()

print("\nAverage financial values by stress level:")
print(stress_analysis)


# ============================================================
# 6. CASH FLOW ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("CASH FLOW ANALYSIS")
print("=" * 60)

cash_flow_counts = df["cash_flow_status"].value_counts()

print("\nCash flow status:")
print(cash_flow_counts)


# ============================================================
# 7. SAVINGS GOAL ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("SAVINGS GOAL ANALYSIS")
print("=" * 60)

goal_counts = df["savings_goal_met"].value_counts()

print("\nSavings goal results:")
print(goal_counts)

goal_percentage = (
    df["savings_goal_met"].mean() * 100
)

print(
    f"\nPercentage of records meeting savings goal: "
    f"{goal_percentage:.2f}%"
)


# ============================================================
# 8. FRAUD ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("FRAUD ANALYSIS")
print("=" * 60)

fraud_counts = df["fraud_flag"].value_counts()

print("\nFraud flag distribution:")
print(fraud_counts)

fraud_percentage = (
    df["fraud_flag"].mean() * 100
)

print(
    f"\nFraud-flagged records: "
    f"{fraud_percentage:.2f}%"
)


# ============================================================
# 9. MONTHLY FINANCIAL TREND
# ============================================================

monthly_data = df.groupby(
    "date"
)[
    [
        "monthly_income",
        "monthly_expense_total",
        "actual_savings"
    ]
].mean()


# ============================================================
# CHART 1 — INCOME VS EXPENSES
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_data.index,
    monthly_data["monthly_income"],
    label="Average Income"
)

plt.plot(
    monthly_data.index,
    monthly_data["monthly_expense_total"],
    label="Average Expenses"
)

plt.title("Average Monthly Income vs Expenses")
plt.xlabel("Date")
plt.ylabel("Amount")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

chart_path = os.path.join(
    OUTPUT_DIR,
    "income_vs_expenses.png"
)

plt.savefig(chart_path, dpi=300)
plt.show()
plt.close()

print(
    f"\n✅ Saved: {chart_path}"
)


# ============================================================
# CHART 2 — ACTUAL SAVINGS TREND
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_data.index,
    monthly_data["actual_savings"],
    label="Average Actual Savings"
)

plt.title("Average Savings Trend")
plt.xlabel("Date")
plt.ylabel("Savings")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

chart_path = os.path.join(
    OUTPUT_DIR,
    "savings_trend.png"
)

plt.savefig(chart_path, dpi=300)
plt.show()
plt.close()

print(
    f"✅ Saved: {chart_path}"
)


# ============================================================
# CHART 3 — SPENDING CATEGORY
# ============================================================

category_counts.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Transactions by Spending Category")
plt.xlabel("Category")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()

chart_path = os.path.join(
    OUTPUT_DIR,
    "spending_category_distribution.png"
)

plt.savefig(chart_path, dpi=300)
plt.show()
plt.close()

print(
    f"✅ Saved: {chart_path}"
)


# ============================================================
# CHART 4 — FINANCIAL STRESS
# ============================================================

stress_counts.plot(
    kind="bar",
    figsize=(8, 6)
)

plt.title("Financial Stress Level Distribution")
plt.xlabel("Financial Stress Level")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

chart_path = os.path.join(
    OUTPUT_DIR,
    "financial_stress_distribution.png"
)

plt.savefig(chart_path, dpi=300)
plt.show()
plt.close()

print(
    f"✅ Saved: {chart_path}"
)


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

correlation_columns = [
    "monthly_income",
    "monthly_expense_total",
    "savings_rate",
    "credit_score",
    "debt_to_income_ratio",
    "loan_payment",
    "investment_amount",
    "emergency_fund",
    "discretionary_spending",
    "essential_spending",
    "actual_savings"
]

correlation_matrix = df[
    correlation_columns
].corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(2))


# ============================================================
# 11. SAVE EDA SUMMARY
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "eda_summary.txt"
)

with open(summary_file, "w", encoding="utf-8") as file:

    file.write("PERSONAL FINANCE ASSISTANT - EDA SUMMARY\n")
    file.write("=" * 60 + "\n\n")

    file.write(
        f"Dataset shape: {df.shape}\n\n"
    )

    file.write(
        f"Average monthly income: "
        f"{df['monthly_income'].mean():.2f}\n"
    )

    file.write(
        f"Average monthly expenses: "
        f"{df['monthly_expense_total'].mean():.2f}\n"
    )

    file.write(
        f"Average actual savings: "
        f"{df['actual_savings'].mean():.2f}\n"
    )

    file.write(
        f"Average savings rate: "
        f"{df['savings_rate'].mean() * 100:.2f}%\n"
    )

    file.write(
        f"Savings goal achievement: "
        f"{goal_percentage:.2f}%\n"
    )

    file.write(
        f"Fraud-flagged records: "
        f"{fraud_percentage:.2f}%\n"
    )

    file.write("\nCategory distribution:\n")
    file.write(category_counts.to_string())

    file.write("\n\nFinancial stress distribution:\n")
    file.write(stress_counts.to_string())

    file.write("\n\nCorrelation matrix:\n")
    file.write(correlation_matrix.round(2).to_string())


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("EDA COMPLETED")
print("=" * 60)

print("\nEDA results saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- income_vs_expenses.png")
print("- savings_trend.png")
print("- spending_category_distribution.png")
print("- financial_stress_distribution.png")
print("- eda_summary.txt")

print("\n✅ Ready for the next IDA stage.")