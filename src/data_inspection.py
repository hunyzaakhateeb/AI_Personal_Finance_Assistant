import os
import pandas as pd


# --------------------------------------------------
# 1. Find project directory
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


# --------------------------------------------------
# 2. Check raw data folder
# --------------------------------------------------
if not os.path.exists(RAW_DIR):
    print("❌ Raw data folder not found:")
    print(RAW_DIR)
    exit()


# --------------------------------------------------
# 3. Find CSV files
# --------------------------------------------------
csv_files = [
    file for file in os.listdir(RAW_DIR)
    if file.lower().endswith(".csv")
]


if not csv_files:
    print("❌ No CSV file found in:")
    print(RAW_DIR)
    exit()


print("\nCSV files found:")
for file in csv_files:
    print(f" - {file}")


# --------------------------------------------------
# 4. Select financial_data.csv
# --------------------------------------------------
if "financial_data.csv" in csv_files:
    file_name = "financial_data.csv"
elif len(csv_files) == 1:
    file_name = csv_files[0]
else:
    print("\n⚠️ Multiple CSV files found.")
    print("Please keep financial_data.csv in data/raw/")
    exit()


file_path = os.path.join(RAW_DIR, file_name)

print("\nSelected dataset:")
print(file_path)


# --------------------------------------------------
# 5. Load dataset
# --------------------------------------------------
try:
    df = pd.read_csv(file_path)
except Exception as e:
    print("\n❌ Error while loading dataset:")
    print(e)
    exit()


# --------------------------------------------------
# 6. Basic information
# --------------------------------------------------
print("\n" + "=" * 60)
print("DATASET INSPECTION")
print("=" * 60)

print("\nDataset shape:")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# --------------------------------------------------
# 7. Column names
# --------------------------------------------------
print("\nColumn names:")
for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")


# --------------------------------------------------
# 8. First 5 rows
# --------------------------------------------------
print("\nFirst 5 rows:")
print(df.head())


# --------------------------------------------------
# 9. Data types
# --------------------------------------------------
print("\nData types:")
print(df.dtypes)


# --------------------------------------------------
# 10. Missing values
# --------------------------------------------------
print("\nMissing values:")
missing_values = df.isnull().sum()

print(missing_values)


# --------------------------------------------------
# 11. Duplicate rows
# --------------------------------------------------
print("\nDuplicate rows:")
duplicate_count = df.duplicated().sum()

print(duplicate_count)


# --------------------------------------------------
# 12. Numerical columns
# --------------------------------------------------
numerical_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_columns)


# --------------------------------------------------
# 13. Categorical columns
# --------------------------------------------------
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)


# --------------------------------------------------
# 14. Statistical summary
# --------------------------------------------------
print("\nStatistical summary:")
print(df.describe(include="all").transpose())


# --------------------------------------------------
# 15. Dataset memory information
# --------------------------------------------------
print("\nDataset information:")
df.info()


print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)