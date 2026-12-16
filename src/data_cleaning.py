import os
import pandas as pd
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")

INPUT_FILE = os.path.join(RAW_DIR, "financial_data.csv")
OUTPUT_FILE = os.path.join(CLEANED_DIR, "cleaned_financial_data.csv")


# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

if not os.path.exists(INPUT_FILE):
    print("❌ Dataset not found:")
    print(INPUT_FILE)
    exit()

# Create cleaned directory if it doesn't exist
os.makedirs(CLEANED_DIR, exist_ok=True)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)

print(f"\nOriginal dataset shape: {df.shape}")


# ============================================================
# 4. INITIAL DATA QUALITY CHECK
# ============================================================

print("\n" + "=" * 60)
print("INITIAL DATA QUALITY CHECK")
print("=" * 60)

print("\nMissing values before cleaning:")
print(df.isnull().sum().sum())

print("\nDuplicate rows before cleaning:")
print(df.duplicated().sum())


# ============================================================
# 5. REMOVE DUPLICATE ROWS
# ============================================================

duplicate_count = df.duplicated().sum()

if duplicate_count > 0:
    df = df.drop_duplicates()
    print(f"\nRemoved {duplicate_count} duplicate rows.")
else:
    print("\nNo duplicate rows found.")


# ============================================================
# 6. CONVERT DATE COLUMN
# ============================================================

print("\n" + "=" * 60)
print("DATE CLEANING")
print("=" * 60)

# Convert date from string to datetime
df["date"] = pd.to_datetime(df["date"], errors="coerce")

invalid_dates = df["date"].isnull().sum()

print(f"\nInvalid dates after conversion: {invalid_dates}")

if invalid_dates > 0:
    print("⚠️ Invalid dates detected.")

    # Remove rows where date could not be converted
    df = df.dropna(subset=["date"])

    print(f"Removed {invalid_dates} rows with invalid dates.")
else:
    print("✅ All dates converted successfully.")


# ============================================================
# 7. STANDARDIZE CATEGORICAL COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("CATEGORICAL DATA CLEANING")
print("=" * 60)

categorical_columns = [
    "financial_scenario",
    "income_type",
    "category",
    "cash_flow_status",
    "financial_stress_level"
]

for column in categorical_columns:

    # Convert to string
    df[column] = df[column].astype(str)

    # Remove unnecessary spaces
    df[column] = df[column].str.strip()

    # Standardize text capitalization
    df[column] = df[column].str.title()

    print(f"✅ Cleaned: {column}")


# ============================================================
# 8. NUMERICAL COLUMN VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL DATA VALIDATION")
print("=" * 60)

numerical_columns = [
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
    "fraud_flag",
    "discretionary_spending",
    "essential_spending",
    "rent_or_mortgage",
    "financial_advice_score",
    "actual_savings",
    "savings_goal_met"
]

for column in numerical_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

    invalid_values = df[column].isnull().sum()

    if invalid_values > 0:
        print(f"⚠️ {column}: {invalid_values} invalid values found.")
    else:
        print(f"✅ {column}: valid numeric values")


# ============================================================
# 9. CHECK FINANCIAL VALUES
# ============================================================

print("\n" + "=" * 60)
print("FINANCIAL VALUE VALIDATION")
print("=" * 60)

financial_columns = [
    "monthly_income",
    "monthly_expense_total",
    "budget_goal",
    "loan_payment",
    "investment_amount",
    "emergency_fund",
    "discretionary_spending",
    "essential_spending",
    "rent_or_mortgage",
    "actual_savings"
]

for column in financial_columns:

    negative_values = (df[column] < 0).sum()

    print(
        f"{column}: "
        f"{negative_values} negative values"
    )


# ============================================================
# 10. CHECK RATIO / SCORE RANGES
# ============================================================

print("\n" + "=" * 60)
print("RANGE VALIDATION")
print("=" * 60)

# Savings rate should normally be between 0 and 1
invalid_savings_rate = (
    (df["savings_rate"] < 0) |
    (df["savings_rate"] > 1)
).sum()

print(
    f"savings_rate outside 0-1 range: "
    f"{invalid_savings_rate}"
)


# Debt-to-income ratio should normally be between 0 and 1
invalid_dti = (
    (df["debt_to_income_ratio"] < 0) |
    (df["debt_to_income_ratio"] > 1)
).sum()

print(
    f"debt_to_income_ratio outside 0-1 range: "
    f"{invalid_dti}"
)


# Credit score validation
invalid_credit_score = (
    (df["credit_score"] < 300) |
    (df["credit_score"] > 850)
).sum()

print(
    f"credit_score outside 300-850 range: "
    f"{invalid_credit_score}"
)


# Financial advice score
invalid_advice_score = (
    (df["financial_advice_score"] < 0) |
    (df["financial_advice_score"] > 100)
).sum()

print(
    f"financial_advice_score outside 0-100 range: "
    f"{invalid_advice_score}"
)


# ============================================================
# 11. CHECK BINARY COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("BINARY COLUMN VALIDATION")
print("=" * 60)

binary_columns = [
    "fraud_flag",
    "savings_goal_met"
]

for column in binary_columns:

    unique_values = sorted(df[column].dropna().unique())

    print(f"{column}: {unique_values}")

    invalid_binary = ~df[column].isin([0, 1])

    print(
        f"Invalid values: "
        f"{invalid_binary.sum()}"
    )


# ============================================================
# 12. CREATE TIME-BASED FEATURES
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.month_name()
df["quarter"] = df["date"].dt.quarter

print("✅ Created year")
print("✅ Created month")
print("✅ Created month_name")
print("✅ Created quarter")


# ============================================================
# 13. CREATE FINANCIAL ANALYSIS FEATURES
# ============================================================

# Calculate disposable income
df["disposable_income"] = (
    df["monthly_income"] -
    df["monthly_expense_total"]
)

# Calculate expense ratio
df["expense_ratio"] = np.where(
    df["monthly_income"] != 0,
    df["monthly_expense_total"] /
    df["monthly_income"],
    0
)

# Calculate investment ratio
df["investment_ratio"] = np.where(
    df["monthly_income"] != 0,
    df["investment_amount"] /
    df["monthly_income"],
    0
)

# Calculate emergency fund coverage
df["emergency_fund_months"] = np.where(
    df["monthly_expense_total"] != 0,
    df["emergency_fund"] /
    df["monthly_expense_total"],
    0
)

print("✅ Created disposable_income")
print("✅ Created expense_ratio")
print("✅ Created investment_ratio")
print("✅ Created emergency_fund_months")


# ============================================================
# 14. ROUND NUMERICAL VALUES
# ============================================================

# Round financial values to 2 decimal places
for column in numerical_columns:
    if column in df.columns:
        df[column] = df[column].round(2)

df["disposable_income"] = df["disposable_income"].round(2)
df["expense_ratio"] = df["expense_ratio"].round(4)
df["investment_ratio"] = df["investment_ratio"].round(4)
df["emergency_fund_months"] = df["emergency_fund_months"].round(2)


# ============================================================
# 15. FINAL MISSING VALUE CHECK
# ============================================================

print("\n" + "=" * 60)
print("FINAL DATA QUALITY CHECK")
print("=" * 60)

missing_values = df.isnull().sum().sum()
duplicate_values = df.duplicated().sum()

print(f"\nMissing values remaining: {missing_values}")
print(f"Duplicate rows remaining: {duplicate_values}")


# ============================================================
# 16. SORT BY DATE
# ============================================================

df = df.sort_values(by=["date", "user_id"])

print("\n✅ Dataset sorted by date and user_id.")


# ============================================================
# 17. SAVE CLEANED DATASET
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("CLEANING COMPLETED")
print("=" * 60)

print(f"\nCleaned dataset saved to:")
print(OUTPUT_FILE)

print(f"\nFinal dataset shape:")
print(df.shape)

print("\nFinal columns:")
for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

print("\nFirst 5 cleaned rows:")
print(df.head())

print("\n✅ Ready for EDA.")