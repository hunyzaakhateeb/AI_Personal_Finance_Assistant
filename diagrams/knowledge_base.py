
"""
SWACHH? No — AI PERSONAL FINANCE ASSISTANT
Knowledge Base Representation and Flowchart Generator

Run from the project root:
    python diagrams/knowledge_base.py

Input:
    data/cleaned/cleaned_financial_data.csv

Output:
    diagrams/knowledge_base.html
"""

import json
from pathlib import Path
from datetime import datetime

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "cleaned_financial_data.csv"
)

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "knowledge_base.html"
)


# ============================================================
# 2. EXPECTED DATASET ATTRIBUTES
# ============================================================

EXPECTED_COLUMNS = [
    "date",
    "user_id",
    "monthly_income",
    "monthly_expense_total",
    "savings_rate",
    "budget_goal",
    "financial_scenario",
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
    "income_type",
    "rent_or_mortgage",
    "category",
    "cash_flow_status",
    "financial_advice_score",
    "financial_stress_level",
    "actual_savings",
    "savings_goal_met",
    "year",
    "month",
    "month_name",
    "quarter",
    "disposable_income",
    "expense_ratio",
    "investment_ratio",
    "emergency_fund_months",
]


# ============================================================
# 3. KNOWLEDGE REPRESENTATION - ONTOLOGY CONCEPTS
# ============================================================

CONCEPTS = [
    {
        "name": "User",
        "description": "Represents an individual whose financial records are analysed.",
        "color": "#2563eb",
        "attributes": [
            {
                "name": "user_id",
                "description": "Unique identifier assigned to each user.",
            }
        ],
    },
    {
        "name": "Time",
        "description": "Represents the date and time-related information of financial records.",
        "color": "#7c3aed",
        "attributes": [
            {"name": "date", "description": "Date of the financial record."},
            {"name": "year", "description": "Year extracted from the date."},
            {"name": "month", "description": "Numerical month extracted from the date."},
            {"name": "month_name", "description": "Name of the month."},
            {"name": "quarter", "description": "Financial record quarter."},
        ],
    },
    {
        "name": "Income",
        "description": "Represents the money received by an individual.",
        "color": "#059669",
        "attributes": [
            {"name": "monthly_income", "description": "Monthly income amount."},
            {"name": "income_type", "description": "Type or source of income."},
        ],
    },
    {
        "name": "Expenses",
        "description": "Represents the money spent by an individual.",
        "color": "#dc6b20",
        "attributes": [
            {"name": "monthly_expense_total", "description": "Total monthly expenses."},
            {"name": "essential_spending", "description": "Spending on essential needs."},
            {"name": "discretionary_spending", "description": "Spending on non-essential items."},
            {"name": "rent_or_mortgage", "description": "Housing-related payment."},
            {"name": "subscription_services", "description": "Subscription service information."},
            {"name": "category", "description": "Financial record category."},
        ],
    },
    {
        "name": "Savings",
        "description": "Represents the money retained after financial commitments and spending.",
        "color": "#0d9488",
        "attributes": [
            {"name": "actual_savings", "description": "Recorded actual savings."},
            {"name": "savings_rate", "description": "Percentage of income saved."},
        ],
    },
    {
        "name": "Budget and Goals",
        "description": "Represents planned financial limits and savings targets.",
        "color": "#9333ea",
        "attributes": [
            {"name": "budget_goal", "description": "User's financial budget or savings goal."},
            {"name": "savings_goal_met", "description": "Indicates whether the savings goal was met."},
        ],
    },
    {
        "name": "Credit",
        "description": "Represents the user's credit-related information.",
        "color": "#475569",
        "attributes": [
            {"name": "credit_score", "description": "Recorded credit score."},
        ],
    },
    {
        "name": "Debt",
        "description": "Represents the user's debt and loan commitments.",
        "color": "#be123c",
        "attributes": [
            {"name": "loan_payment", "description": "Loan repayment amount."},
            {"name": "debt_to_income_ratio", "description": "Debt compared with income."},
        ],
    },
    {
        "name": "Investment",
        "description": "Represents the user's investment-related financial information.",
        "color": "#0284c7",
        "attributes": [
            {"name": "investment_amount", "description": "Recorded investment amount."},
            {"name": "investment_ratio", "description": "Investment amount relative to income."},
        ],
    },
    {
        "name": "Emergency Fund",
        "description": "Represents funds available for unexpected financial needs.",
        "color": "#ca8a04",
        "attributes": [
            {"name": "emergency_fund", "description": "Recorded emergency fund amount."},
            {"name": "emergency_fund_months", "description": "Estimated months of expenses covered by the emergency fund."},
        ],
    },
    {
        "name": "Transactions",
        "description": "Represents transaction activity in the financial records.",
        "color": "#64748b",
        "attributes": [
            {"name": "transaction_count", "description": "Number of recorded transactions."},
        ],
    },
    {
        "name": "Financial Status",
        "description": "Represents the financial condition and stress indicators.",
        "color": "#4f46e5",
        "attributes": [
            {"name": "cash_flow_status", "description": "Positive, neutral, or negative cash flow label."},
            {"name": "financial_stress_level", "description": "Recorded financial stress category."},
            {"name": "financial_scenario", "description": "Financial scenario associated with the record."},
        ],
    },
    {
        "name": "Financial Risk and Advice",
        "description": "Represents risk-related labels and financial advice indicators.",
        "color": "#e11d48",
        "attributes": [
            {"name": "fraud_flag", "description": "Dataset label indicating a possible fraud-related record."},
            {"name": "financial_advice_score", "description": "Recorded financial advice score."},
        ],
    },
    {
        "name": "Derived Financial Indicators",
        "description": "Represents indicators calculated during feature engineering.",
        "color": "#0891b2",
        "attributes": [
            {"name": "disposable_income", "description": "Income remaining after recorded expenses."},
            {"name": "expense_ratio", "description": "Expenses relative to income."},
        ],
    },
]


# ============================================================
# 4. SEMANTIC RELATIONSHIPS
# ============================================================

RELATIONSHIPS = [
    ("User", "has", "Financial Records"),
    ("Financial Records", "belong to", "Time"),
    ("User", "receives", "Income"),
    ("User", "incurs", "Expenses"),
    ("User", "maintains", "Savings"),
    ("User", "sets", "Budget and Goals"),
    ("User", "has", "Credit Information"),
    ("User", "has", "Debt"),
    ("User", "makes", "Investments"),
    ("User", "maintains", "Emergency Fund"),
    ("User", "performs", "Transactions"),
    ("Income", "contributes to", "Disposable Income"),
    ("Expenses", "reduce", "Disposable Income"),
    ("Income", "is used to calculate", "Expense Ratio"),
    ("Income", "is used to calculate", "Savings Rate"),
    ("Debt", "influences", "Financial Status"),
    ("Savings", "contribute to", "Financial Goals"),
    ("Transactions", "may contain", "Risk Indicators"),
    ("Financial Records", "are analysed by", "AI Assistant"),
]


# ============================================================
# 5. FINANCIAL KNOWLEDGE RULES
# ============================================================

FINANCIAL_RULES = [
    {
        "id": "R01",
        "category": "Income and Expenses",
        "name": "Disposable Income Analysis",
        "condition": "Disposable income = monthly income - monthly expenses.",
        "conclusion": "The result indicates the amount remaining after recorded expenses.",
        "type": "Calculation",
        "explanation": "Disposable income helps the assistant understand how much income remains after expenses.",
    },
    {
        "id": "R02",
        "category": "Income and Expenses",
        "name": "Expense Ratio Analysis",
        "condition": "Expense ratio = monthly expenses / monthly income.",
        "conclusion": "A higher ratio indicates that a larger proportion of income is being spent.",
        "type": "Calculation",
        "explanation": "The expense ratio helps compare expenses with income.",
    },
    {
        "id": "R03",
        "category": "Cash Flow",
        "name": "Negative Cash Flow",
        "condition": "Recorded expenses are greater than recorded income.",
        "conclusion": "The financial record indicates negative cash flow.",
        "type": "Logical Rule",
        "explanation": "Negative cash flow means expenses exceed income in the analysed record.",
    },
    {
        "id": "R04",
        "category": "Cash Flow",
        "name": "Positive Cash Flow",
        "condition": "Recorded income is greater than recorded expenses.",
        "conclusion": "The financial record indicates positive cash flow.",
        "type": "Logical Rule",
        "explanation": "Positive cash flow means income exceeds expenses in the analysed record.",
    },
    {
        "id": "R05",
        "category": "Savings",
        "name": "Positive Savings",
        "condition": "Recorded actual savings are greater than zero.",
        "conclusion": "The record indicates a positive savings amount.",
        "type": "Logical Rule",
        "explanation": "The assistant can use the recorded savings amount to discuss saving behaviour.",
    },
    {
        "id": "R06",
        "category": "Savings",
        "name": "Zero or Negative Savings",
        "condition": "Recorded actual savings are zero or below zero.",
        "conclusion": "The record does not indicate positive savings.",
        "type": "Logical Rule",
        "explanation": "This may indicate that the user has limited or no recorded savings for that period.",
    },
    {
        "id": "R07",
        "category": "Savings",
        "name": "Savings Goal Achievement",
        "condition": "The savings_goal_met field indicates that the goal was achieved.",
        "conclusion": "The recorded savings goal was met.",
        "type": "Dataset Rule",
        "explanation": "The assistant can use this dataset label to discuss goal achievement.",
    },
    {
        "id": "R08",
        "category": "Savings",
        "name": "Savings Rate Analysis",
        "condition": "Analyse the recorded savings_rate in relation to income.",
        "conclusion": "The savings rate describes the proportion of income saved.",
        "type": "Analytical Rule",
        "explanation": "Savings rate helps understand saving behaviour over the available records.",
    },
    {
        "id": "R09",
        "category": "Debt",
        "name": "Debt Burden Analysis",
        "condition": "Analyse debt_to_income_ratio along with income and loan payment.",
        "conclusion": "The values help describe the user's recorded debt commitment.",
        "type": "Analytical Rule",
        "explanation": "Debt-to-income information provides context about debt relative to income. Interpretation depends on the user's circumstances.",
    },
    {
        "id": "R10",
        "category": "Debt",
        "name": "Loan Commitment",
        "condition": "A loan_payment value is present in the financial record.",
        "conclusion": "The loan payment should be considered when analysing affordability.",
        "type": "Logical Rule",
        "explanation": "Existing loan commitments can affect the amount available for a new purchase.",
    },
    {
        "id": "R11",
        "category": "Emergency Fund",
        "name": "Emergency Fund Coverage",
        "condition": "Analyse emergency_fund and emergency_fund_months.",
        "conclusion": "The values estimate how much recorded expense coverage the fund provides.",
        "type": "Analytical Rule",
        "explanation": "Emergency fund coverage is useful when discussing financial preparedness.",
    },
    {
        "id": "R12",
        "category": "Credit",
        "name": "Credit Score Analysis",
        "condition": "A credit_score value is available.",
        "conclusion": "The recorded credit score can be included in credit-related analysis.",
        "type": "Analytical Rule",
        "explanation": "Credit score interpretation depends on the scoring system and its applicable ranges.",
    },
    {
        "id": "R13",
        "category": "Financial Risk",
        "name": "Fraud-Related Dataset Label",
        "condition": "The fraud_flag field contains a positive label.",
        "conclusion": "The record is labelled as fraud-related in the dataset.",
        "type": "Dataset Rule",
        "explanation": "A dataset label is not independent proof that fraud has occurred.",
    },
    {
        "id": "R14",
        "category": "Financial Risk",
        "name": "Anomaly Identification",
        "condition": "The Isolation Forest model classifies a record as an anomaly.",
        "conclusion": "The record is flagged as unusual and may require further examination.",
        "type": "Machine Learning Rule",
        "explanation": "An anomaly is an unusual observation, not necessarily fraud or an error.",
    },
    {
        "id": "R15",
        "category": "Forecasting",
        "name": "Financial Forecasting",
        "condition": "A trained forecasting model generates a future estimate.",
        "conclusion": "The assistant can present the estimate with its historical-data limitations.",
        "type": "Machine Learning Rule",
        "explanation": "Forecasts are estimates based on historical patterns and should not be treated as guaranteed future values.",
    },
]


# ============================================================
# 6. FIRST-ORDER LOGICAL PROPOSITIONS
# ============================================================

LOGICAL_PROPOSITIONS = [
    {
        "id": "P01",
        "name": "Income and Expenses",
        "statement": "For every user, if income is greater than expenses, the record indicates positive cash flow.",
        "logic": "∀x ((Income(x) > Expenses(x)) → PositiveCashFlow(x))",
    },
    {
        "id": "P02",
        "name": "Negative Cash Flow",
        "statement": "For every user, if expenses are greater than income, the record indicates negative cash flow.",
        "logic": "∀x ((Expenses(x) > Income(x)) → NegativeCashFlow(x))",
    },
    {
        "id": "P03",
        "name": "Savings",
        "statement": "For every user, if actual savings are greater than zero, the record indicates positive savings.",
        "logic": "∀x ((ActualSavings(x) > 0) → PositiveSavings(x))",
    },
    {
        "id": "P04",
        "name": "Financial Records",
        "statement": "Every financial record belongs to a user.",
        "logic": "∀r (FinancialRecord(r) → ∃u (User(u) ∧ BelongsTo(r,u)))",
    },
    {
        "id": "P05",
        "name": "Anomaly Detection",
        "statement": "If a financial record is classified as an anomaly, it is flagged for further examination.",
        "logic": "∀r (Anomaly(r) → RequiresReview(r))",
    },
]


# ============================================================
# 7. SYSTEM ARCHITECTURE FLOWCHART
# ============================================================

SYSTEM_FLOW = [
    {
        "title": "Financial Dataset",
        "subtitle": "Historical financial records",
        "detail": "Income, expenses, savings, debt, credit score and other attributes.",
        "kind": "data",
    },
    {
        "title": "Data Processing",
        "subtitle": "Cleaning and feature engineering",
        "detail": "Missing-value checks, duplicate checks, date conversion and derived features.",
        "kind": "process",
    },
    {
        "title": "Statistical Analysis",
        "subtitle": "Data science component",
        "detail": "EDA, anomaly detection, predictive modelling and statistical validation.",
        "kind": "process",
    },
    {
        "title": "Knowledge Base",
        "subtitle": "Knowledge representation",
        "detail": "Ontology concepts, semantic relationships, financial rules and logical propositions.",
        "kind": "knowledge",
    },
    {
        "title": "Python Financial Assistant",
        "subtitle": "Data retrieval and calculations",
        "detail": "Selects the user's records, calculates financial values and prepares evidence.",
        "kind": "process",
    },
    {
        "title": "Gemini AI",
        "subtitle": "Natural language processing",
        "detail": "Understands the user's question and explains calculated results in natural language.",
        "kind": "ai",
    },
    {
        "title": "Financial Answer",
        "subtitle": "User-facing output",
        "detail": "Displays calculated financial data and a concise AI-generated explanation.",
        "kind": "output",
    },
]


# ============================================================
# 8. AI QUESTION-PROCESSING FLOWCHART
# ============================================================

AI_FLOW = [
    {
        "title": "User Selects Profile",
        "subtitle": "User ID selection",
        "detail": "The assistant identifies which user's financial records should be analysed.",
        "kind": "data",
    },
    {
        "title": "User Enters Question",
        "subtitle": "Natural language input",
        "detail": "Example: Can I afford a ₹50,000 mobile next month?",
        "kind": "data",
    },
    {
        "title": "Gemini Intent Detection",
        "subtitle": "Question understanding",
        "detail": "Identifies intent, amount, time period, category and whether financial data is required.",
        "kind": "ai",
    },
    {
        "title": "Python Selects Relevant Data",
        "subtitle": "User-specific data selection",
        "detail": "Selects relevant attributes such as income, expenses, savings and loan commitments.",
        "kind": "process",
    },
    {
        "title": "Knowledge Base Rules",
        "subtitle": "Financial knowledge",
        "detail": "Uses relevant financial concepts and rules to guide the analysis.",
        "kind": "knowledge",
    },
    {
        "title": "Python Financial Calculation",
        "subtitle": "Evidence-based result",
        "detail": "Calculates the answer using the selected user's available dataset records.",
        "kind": "process",
    },
    {
        "title": "Gemini Explanation",
        "subtitle": "Natural language response",
        "detail": "Explains the supplied calculated result without inventing financial values.",
        "kind": "ai",
    },
    {
        "title": "Display Final Answer",
        "subtitle": "Calculated data + explanation",
        "detail": "Shows the financial calculation first, followed by the AI explanation.",
        "kind": "output",
    },
]


# ============================================================
# 9. DATASET VALIDATION
# ============================================================

def validate_dataset():
    """Validate the cleaned dataset schema without loading its full contents."""

    result = {
        "file_found": False,
        "actual_columns": [],
        "missing_columns": [],
        "extra_columns": [],
        "duplicate_columns": [],
        "valid": False,
        "row_count": None,
        "error": None,
    }

    if not DATASET_PATH.exists():
        result["error"] = (
            "Cleaned dataset not found. Expected file: "
            + str(DATASET_PATH)
        )
        return result

    result["file_found"] = True

    try:
        # Read only the header and row count.
        df = pd.read_csv(DATASET_PATH, nrows=0)
        actual_columns = list(df.columns)

        result["actual_columns"] = actual_columns
        result["missing_columns"] = [
            col for col in EXPECTED_COLUMNS
            if col not in actual_columns
        ]
        result["extra_columns"] = [
            col for col in actual_columns
            if col not in EXPECTED_COLUMNS
        ]

        result["duplicate_columns"] = [
            col for col in set(actual_columns)
            if actual_columns.count(col) > 1
        ]

        # Count records without loading the entire dataset into memory.
        with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
            result["row_count"] = max(sum(1 for _ in file) - 1, 0)

        result["valid"] = (
            set(actual_columns) == set(EXPECTED_COLUMNS)
            and len(actual_columns) == len(EXPECTED_COLUMNS)
            and not result["duplicate_columns"]
        )

    except Exception as error:
        result["error"] = str(error)

    return result


# ============================================================
# 10. KNOWLEDGE BASE VALIDATION
# ============================================================

def validate_knowledge_base():
    mapped_columns = []

    for concept in CONCEPTS:
        for attribute in concept["attributes"]:
            mapped_columns.append(attribute["name"])

    duplicate_mappings = sorted({
        col for col in mapped_columns
        if mapped_columns.count(col) > 1
    })

    missing_mappings = [
        col for col in EXPECTED_COLUMNS
        if col not in mapped_columns
    ]

    extra_mappings = [
        col for col in mapped_columns
        if col not in EXPECTED_COLUMNS
    ]

    return {
        "concept_count": len(CONCEPTS),
        "mapped_attribute_count": len(mapped_columns),
        "relationship_count": len(RELATIONSHIPS),
        "rule_count": len(FINANCIAL_RULES),
        "proposition_count": len(LOGICAL_PROPOSITIONS),
        "missing_mappings": missing_mappings,
        "extra_mappings": extra_mappings,
        "duplicate_mappings": duplicate_mappings,
        "valid": (
            set(mapped_columns) == set(EXPECTED_COLUMNS)
            and len(mapped_columns) == len(EXPECTED_COLUMNS)
            and not duplicate_mappings
        ),
    }


# ============================================================
# 11. HTML GENERATION
# ============================================================

def generate_html(dataset_status, knowledge_status):

    data = {
        "concepts": CONCEPTS,
        "relationships": RELATIONSHIPS,
        "rules": FINANCIAL_RULES,
        "propositions": LOGICAL_PROPOSITIONS,
        "system_flow": SYSTEM_FLOW,
        "ai_flow": AI_FLOW,
        "dataset_status": dataset_status,
        "knowledge_status": knowledge_status,
        "expected_columns": EXPECTED_COLUMNS,
        "generated_at": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
    }

    json_data = json.dumps(data, ensure_ascii=False)

    html_content = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Personal Finance Assistant - Knowledge Base</title>

<style>
:root {
    --bg: #f4f6fb;
    --panel: #ffffff;
    --text: #182235;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #4f46e5;
    --primary-light: #eef2ff;
    --green: #15803d;
    --red: #b91c1c;
    --shadow: 0 5px 20px rgba(15, 23, 42, 0.06);
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Arial, Helvetica, sans-serif;
    line-height: 1.6;
}

header {
    padding: 35px 7%;
    color: white;
    background: linear-gradient(120deg, #172554, #4338ca, #2563eb);
}

header h1 {
    margin: 0;
    font-size: 30px;
}

header p {
    margin: 8px 0 0;
    color: #dbeafe;
}

.container {
    width: min(1200px, 92%);
    margin: 28px auto 60px;
}

nav {
    display: flex;
    gap: 9px;
    flex-wrap: wrap;
    background: white;
    padding: 14px;
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 24px;
    box-shadow: var(--shadow);
}

nav a {
    text-decoration: none;
    color: #3730a3;
    background: #eef2ff;
    padding: 8px 12px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
}

section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: var(--shadow);
    scroll-margin-top: 15px;
}

h2 {
    margin: 0 0 8px;
    font-size: 23px;
}

.section-description {
    color: var(--muted);
    margin-top: 0;
    margin-bottom: 20px;
}

.stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 14px;
    margin: 20px 0;
}

.stat {
    background: #f8fafc;
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 10px;
}

.stat strong {
    display: block;
    font-size: 26px;
    color: var(--primary);
}

.stat span {
    color: var(--muted);
    font-size: 13px;
}

.search {
    width: 100%;
    padding: 12px 14px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    margin-bottom: 16px;
    font-size: 15px;
}

.concept-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
}

.concept {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

.concept-heading {
    padding: 13px 15px;
    color: white;
    font-weight: bold;
}

.concept-body {
    padding: 14px;
}

.concept-body p {
    color: var(--muted);
    font-size: 13px;
    margin-top: 0;
}

.attribute {
    padding: 8px 10px;
    background: #f8fafc;
    border: 1px solid #edf0f5;
    border-radius: 6px;
    margin: 7px 0;
    font-size: 13px;
}

.attribute strong {
    color: #3730a3;
}

.relationship-list {
    display: grid;
    gap: 9px;
}

.relationship {
    display: grid;
    grid-template-columns: 1fr 150px 1fr;
    align-items: center;
    gap: 10px;
    padding: 12px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
}

.relationship .subject,
.relationship .object {
    font-weight: 600;
}

.relationship .predicate {
    color: var(--primary);
    text-align: center;
    font-size: 13px;
}

.rule-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 13px;
}

.rule {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px;
    background: #fff;
}

.rule-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 9px;
}

.rule-id {
    font-weight: bold;
    color: var(--primary);
}

.rule-category {
    font-size: 11px;
    padding: 4px 8px;
    background: #eef2ff;
    color: #3730a3;
    border-radius: 20px;
}

.rule h3 {
    margin: 7px 0;
    font-size: 16px;
}

.rule p {
    font-size: 13px;
    color: var(--muted);
    margin: 7px 0;
}

.rule .logic {
    background: #f8fafc;
    padding: 9px;
    border-radius: 6px;
    color: #334155;
}

.proposition {
    border-left: 4px solid var(--primary);
    background: #f8fafc;
    padding: 14px;
    margin: 12px 0;
    border-radius: 6px;
}

.proposition strong {
    display: block;
    margin-bottom: 5px;
}

.formula {
    display: block;
    overflow-wrap: anywhere;
    font-family: Consolas, monospace;
    background: #eef2ff;
    padding: 9px;
    margin-top: 8px;
    border-radius: 6px;
    color: #3730a3;
    font-size: 13px;
}

.flow {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0;
    padding: 12px 0;
}

.flow-node {
    width: min(700px, 95%);
    border: 1px solid var(--border);
    border-left: 6px solid var(--primary);
    border-radius: 10px;
    padding: 15px 18px;
    background: white;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
}

.flow-node h3 {
    margin: 0 0 3px;
    font-size: 16px;
}

.flow-node .subtitle {
    color: var(--primary);
    font-size: 12px;
    font-weight: bold;
    margin-bottom: 5px;
}

.flow-node p {
    margin: 0;
    color: var(--muted);
    font-size: 13px;
}

.flow-node.data {
    border-left-color: #2563eb;
}

.flow-node.process {
    border-left-color: #0d9488;
}

.flow-node.knowledge {
    border-left-color: #9333ea;
}

.flow-node.ai {
    border-left-color: #d97706;
}

.flow-node.output {
    border-left-color: #15803d;
}

.flow-arrow {
    color: #64748b;
    font-size: 25px;
    line-height: 1.5;
    font-weight: bold;
}

.flow-label {
    color: var(--muted);
    text-align: center;
    font-size: 12px;
    margin: 4px 0;
}

.note {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e40af;
    padding: 13px 15px;
    border-radius: 8px;
    font-size: 13px;
    margin: 15px 0;
}

.status {
    padding: 12px 15px;
    border-radius: 8px;
    margin: 10px 0;
    font-size: 14px;
}

.status.success {
    color: #166534;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
}

.status.warning {
    color: #92400e;
    background: #fffbeb;
    border: 1px solid #fde68a;
}

.column-list {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 12px;
}

.column-tag {
    font-family: Consolas, monospace;
    font-size: 12px;
    background: #f1f5f9;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 8px;
}

footer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    padding: 20px;
}

@media (max-width: 650px) {
    header {
        padding: 25px 5%;
    }

    header h1 {
        font-size: 23px;
    }

    section {
        padding: 17px;
    }

    .relationship {
        grid-template-columns: 1fr;
        gap: 3px;
    }

    .relationship .predicate {
        text-align: left;
    }
}

@media print {
    body {
        background: white;
    }

    nav {
        display: none;
    }

    section {
        box-shadow: none;
        break-inside: avoid;
    }
}
</style>
</head>

<body>

<header>
    <h1>AI Personal Finance Assistant</h1>
    <p>Knowledge Representation, Financial Rules and System Flowcharts</p>
    <p>AI and Data Science Project | Review 1</p>
</header>

<div class="container">

<nav>
    <a href="#overview">Overview</a>
    <a href="#problem">Problem Identification</a>
    <a href="#techniques">AI Techniques</a>
    <a href="#ontology">Ontology</a>
    <a href="#relationships">Relationships</a>
    <a href="#rules">Financial Rules</a>
    <a href="#logic">Logical Propositions</a>
    <a href="#architecture">System Architecture</a>
    <a href="#ai-flow">AI Question Processing</a>
    <a href="#validation">Dataset Validation</a>
</nav>

<section id="overview">
    <h2>Knowledge Base Overview</h2>
    <p class="section-description">
        A structured representation of financial concepts, attributes,
        relationships and logical rules used by the AI Personal Finance Assistant.
    </p>

    <div class="stats" id="overviewStats"></div>

    <div class="note">
        The knowledge base provides structured financial knowledge.
        Python performs numerical calculations using the selected user's
        available records, while Gemini understands questions and explains
        the calculated results.
    </div>
</section>

<section id="problem">
    <h2>1. Problem Identification</h2>
    <p class="section-description">
        Understanding personal financial information can be difficult when
        income, expenses, savings, debts and financial goals are spread across
        multiple records.
    </p>

    <p>
        Users may find it challenging to understand their spending patterns,
        evaluate savings, analyse financial commitments and make informed
        financial decisions.
    </p>

    <p>
        The AI Personal Finance Assistant aims to provide a conversational
        interface that analyses available financial records and presents
        understandable, data-supported financial insights.
    </p>
</section>

<section id="techniques">
    <h2>2. AI and Data Science Techniques Used</h2>
    <p class="section-description">
        The project combines natural language processing, rule-based
        knowledge representation and data science methods.
    </p>

    <div class="rule-grid">
        <div class="rule">
            <h3>Natural Language Processing</h3>
            <p>Gemini AI identifies the intent and relevant parameters from the user's natural-language question.</p>
        </div>

        <div class="rule">
            <h3>Knowledge Representation</h3>
            <p>Ontology concepts, semantic relationships and financial rules organise domain knowledge.</p>
        </div>

        <div class="rule">
            <h3>Exploratory Data Analysis</h3>
            <p>Statistical summaries and visualisations help understand financial patterns.</p>
        </div>

        <div class="rule">
            <h3>Anomaly Detection</h3>
            <p>Isolation Forest identifies unusual financial records that may need further examination.</p>
        </div>

        <div class="rule">
            <h3>Predictive Modelling</h3>
            <p>Linear Regression and Random Forest models are evaluated for historical financial forecasting.</p>
        </div>

        <div class="rule">
            <h3>Rule-Based Financial Analysis</h3>
            <p>Financial conditions and logical rules help interpret calculated financial indicators.</p>
        </div>
    </div>
</section>

<section id="ontology">
    <h2>3. Knowledge Representation - Ontology</h2>
    <p class="section-description">
        Ontology organises the financial domain into concepts and their
        corresponding dataset attributes.
    </p>

    <input
        id="conceptSearch"
        class="search"
        type="text"
        placeholder="Search concepts or attributes..."
    >

    <div class="concept-grid" id="conceptGrid"></div>
</section>

<section id="relationships">
    <h2>4. Semantic Relationships</h2>
    <p class="section-description">
        Semantic relationships describe how the financial concepts are
        connected to one another.
    </p>

    <input
        id="relationshipSearch"
        class="search"
        type="text"
        placeholder="Search relationships..."
    >

    <div class="relationship-list" id="relationshipList"></div>
</section>

<section id="rules">
    <h2>5. Financial Knowledge Rules</h2>
    <p class="section-description">
        These rules describe financial conditions and the conclusions
        that can be drawn from the available records.
    </p>

    <input
        id="ruleSearch"
        class="search"
        type="text"
        placeholder="Search financial rules..."
    >

    <div class="rule-grid" id="ruleGrid"></div>
</section>

<section id="logic">
    <h2>6. Logical Propositions</h2>
    <p class="section-description">
        First-order logic represents financial knowledge using predicates,
        variables and logical conditions.
    </p>

    <div id="propositionList"></div>
</section>

<section id="architecture">
    <h2>7. Complete System Architecture Flowchart</h2>
    <p class="section-description">
        Overall flow of data and processing in the AI Personal Finance Assistant.
    </p>

    <div class="note">
        The architecture combines the data science component and AI assistant
        component. The knowledge base guides interpretation; it is not a
        separate financial database or an independent retrieval engine.
    </div>

    <div class="flow" id="systemFlow"></div>
</section>

<section id="ai-flow">
    <h2>8. AI Question-Processing Flowchart</h2>
    <p class="section-description">
        Step-by-step processing of a user's financial question.
    </p>

    <div class="note">
        Example question: "Can I afford a ₹50,000 mobile next month?"
        Gemini identifies the intent and parameters. Python selects the
        relevant user-specific data and performs the financial calculation.
        Gemini then explains the supplied result.
    </div>

    <div class="flow" id="aiFlow"></div>
</section>

<section id="validation">
    <h2>9. Dataset and Knowledge Base Validation</h2>
    <p class="section-description">
        Checks whether the expected cleaned dataset attributes are represented
        in the knowledge base.
    </p>

    <div id="validationResults"></div>

    <h3>Expected Dataset Attributes</h3>
    <div class="column-list" id="columnList"></div>
</section>

<footer>
    AI Personal Finance Assistant | Knowledge Base Dashboard
    <br>
    Generated on: <span id="generatedAt"></span>
</footer>

</div>

<script>
const DATA = __DATA_JSON__;

function renderOverview() {
    const k = DATA.knowledge_status;

    const items = [
        ["Ontology Concepts", k.concept_count],
        ["Dataset Attributes Mapped", k.mapped_attribute_count],
        ["Semantic Relationships", k.relationship_count],
        ["Financial Rules", k.rule_count],
        ["Logical Propositions", k.proposition_count],
        ["Expected Dataset Columns", DATA.expected_columns.length]
    ];

    document.getElementById("overviewStats").innerHTML =
        items.map(item => `
            <div class="stat">
                <strong>${item[1]}</strong>
                <span>${item[0]}</span>
            </div>
        `).join("");
}

function renderConcepts(searchText = "") {
    const query = searchText.toLowerCase();

    const filtered = DATA.concepts.filter(concept => {
        const conceptText = (
            concept.name + " " +
            concept.description + " " +
            concept.attributes.map(a =>
                a.name + " " + a.description
            ).join(" ")
        ).toLowerCase();

        return conceptText.includes(query);
    });

    document.getElementById("conceptGrid").innerHTML =
        filtered.map(concept => `
            <div class="concept">
                <div class="concept-heading"
                     style="background:${concept.color}">
                    ${concept.name}
                </div>

                <div class="concept-body">
                    <p>${concept.description}</p>

                    ${concept.attributes.map(attribute => `
                        <div class="attribute">
                            <strong>${attribute.name}</strong>
                            <br>
                            ${attribute.description}
                        </div>
                    `).join("")}
                </div>
            </div>
        `).join("");

    if (filtered.length === 0) {
        document.getElementById("conceptGrid").innerHTML =
            "<p>No matching concepts found.</p>";
    }
}

function renderRelationships(searchText = "") {
    const query = searchText.toLowerCase();

    const filtered = DATA.relationships.filter(relation =>
        relation.join(" ").toLowerCase().includes(query)
    );

    document.getElementById("relationshipList").innerHTML =
        filtered.map(relation => `
            <div class="relationship">
                <div class="subject">${relation[0]}</div>
                <div class="predicate">${relation[1]}</div>
                <div class="object">${relation[2]}</div>
            </div>
        `).join("");

    if (filtered.length === 0) {
        document.getElementById("relationshipList").innerHTML =
            "<p>No matching relationships found.</p>";
    }
}

function renderRules(searchText = "") {
    const query = searchText.toLowerCase();

    const filtered = DATA.rules.filter(rule =>
        JSON.stringify(rule).toLowerCase().includes(query)
    );

    document.getElementById("ruleGrid").innerHTML =
        filtered.map(rule => `
            <div class="rule">
                <div class="rule-top">
                    <span class="rule-id">${rule.id}</span>
                    <span class="rule-category">${rule.category}</span>
                </div>

                <h3>${rule.name}</h3>

                <p><strong>Condition:</strong></p>
                <p class="logic">${rule.condition}</p>

                <p><strong>Conclusion:</strong></p>
                <p>${rule.conclusion}</p>

                <p><strong>Rule type:</strong> ${rule.type}</p>

                <p>${rule.explanation}</p>
            </div>
        `).join("");

    if (filtered.length === 0) {
        document.getElementById("ruleGrid").innerHTML =
            "<p>No matching rules found.</p>";
    }
}

function renderPropositions() {
    document.getElementById("propositionList").innerHTML =
        DATA.propositions.map(proposition => `
            <div class="proposition">
                <strong>${proposition.id} - ${proposition.name}</strong>
                ${proposition.statement}
                <span class="formula">${proposition.logic}</span>
            </div>
        `).join("");
}

function renderFlow(containerId, steps) {
    const container = document.getElementById(containerId);

    container.innerHTML = steps.map((step, index) => `
        <div class="flow-node ${step.kind}">
            <h3>${index + 1}. ${step.title}</h3>
            <div class="subtitle">${step.subtitle}</div>
            <p>${step.detail}</p>
        </div>

        ${index < steps.length - 1
            ? '<div class="flow-arrow" aria-hidden="true">↓</div>'
            : ''}
    `).join("");
}

function renderValidation() {
    const dataset = DATA.dataset_status;
    const knowledge = DATA.knowledge_status;

    const resultContainer =
        document.getElementById("validationResults");

    let html = "";

    if (dataset.valid) {
        html += `
            <div class="status success">
                ✓ Dataset schema validation passed.
                ${dataset.actual_columns.length} expected columns found.
                ${dataset.row_count} data records detected.
            </div>
        `;
    } else if (!dataset.file_found) {
        html += `
            <div class="status warning">
                ⚠ Cleaned dataset file was not found.
                ${dataset.error || ""}
                The knowledge base can still be viewed, but dataset
                schema validation could not be completed.
            </div>
        `;
    } else {
        html += `
            <div class="status warning">
                ⚠ Dataset schema validation needs attention.
                ${dataset.error || ""}
            </div>
        `;
    }

    if (knowledge.valid) {
        html += `
            <div class="status success">
                ✓ Knowledge representation validation passed.
                Every expected dataset attribute is mapped exactly once.
            </div>
        `;
    } else {
        html += `
            <div class="status warning">
                ⚠ Knowledge representation validation failed.
                Check missing, extra or duplicate attribute mappings.
            </div>
        `;
    }

    if (knowledge.missing_mappings.length > 0) {
        html += `
            <p><strong>Missing mappings:</strong>
            ${knowledge.missing_mappings.join(", ")}</p>
        `;
    }

    if (knowledge.extra_mappings.length > 0) {
        html += `
            <p><strong>Extra mappings:</strong>
            ${knowledge.extra_mappings.join(", ")}</p>
        `;
    }

    if (knowledge.duplicate_mappings.length > 0) {
        html += `
            <p><strong>Duplicate mappings:</strong>
            ${knowledge.duplicate_mappings.join(", ")}</p>
        `;
    }

    if (dataset.missing_columns.length > 0) {
        html += `
            <p><strong>Missing dataset columns:</strong>
            ${dataset.missing_columns.join(", ")}</p>
        `;
    }

    if (dataset.extra_columns.length > 0) {
        html += `
            <p><strong>Unexpected dataset columns:</strong>
            ${dataset.extra_columns.join(", ")}</p>
        `;
    }

    if (dataset.duplicate_columns.length > 0) {
        html += `
            <p><strong>Duplicate dataset columns:</strong>
            ${dataset.duplicate_columns.join(", ")}</p>
        `;
    }

    resultContainer.innerHTML = html;

    document.getElementById("columnList").innerHTML =
        DATA.expected_columns.map(column =>
            `<span class="column-tag">${column}</span>`
        ).join("");
}

document.getElementById("conceptSearch")
    .addEventListener("input", event =>
        renderConcepts(event.target.value)
    );

document.getElementById("relationshipSearch")
    .addEventListener("input", event =>
        renderRelationships(event.target.value)
    );

document.getElementById("ruleSearch")
    .addEventListener("input", event =>
        renderRules(event.target.value)
    );

renderOverview();
renderConcepts();
renderRelationships();
renderRules();
renderPropositions();
renderFlow("systemFlow", DATA.system_flow);
renderFlow("aiFlow", DATA.ai_flow);
renderValidation();

document.getElementById("generatedAt").textContent =
    DATA.generated_at;
</script>

</body>
</html>
"""

    return html_content.replace("__DATA_JSON__", json_data)


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("AI PERSONAL FINANCE ASSISTANT")
    print("KNOWLEDGE BASE GENERATION")
    print("=" * 65)

    print("\n[1/4] Validating cleaned dataset...")
    dataset_status = validate_dataset()

    if dataset_status["valid"]:
        print("SUCCESS: Dataset schema validation passed.")
        print("Records:", dataset_status["row_count"])
        print("Columns:", len(dataset_status["actual_columns"]))
    elif not dataset_status["file_found"]:
        print("WARNING:", dataset_status["error"])
    else:
        print("WARNING: Dataset schema validation needs attention.")
        print("Missing columns:", dataset_status["missing_columns"])
        print("Extra columns:", dataset_status["extra_columns"])
        print("Duplicate columns:", dataset_status["duplicate_columns"])

    print("\n[2/4] Validating knowledge representation...")
    knowledge_status = validate_knowledge_base()

    print("Ontology concepts:", knowledge_status["concept_count"])
    print("Mapped attributes:", knowledge_status["mapped_attribute_count"])
    print("Semantic relationships:", knowledge_status["relationship_count"])
    print("Financial rules:", knowledge_status["rule_count"])
    print("Logical propositions:", knowledge_status["proposition_count"])

    if knowledge_status["valid"]:
        print("SUCCESS: All expected attributes are mapped exactly once.")
    else:
        print("WARNING: Knowledge representation validation failed.")
        print("Missing:", knowledge_status["missing_mappings"])
        print("Extra:", knowledge_status["extra_mappings"])
        print("Duplicates:", knowledge_status["duplicate_mappings"])

    print("\n[3/4] Preparing system architecture and AI flowcharts...")
    print("Complete system architecture: Ready")
    print("AI question-processing flowchart: Ready")

    print("\n[4/4] Generating HTML dashboard...")

    html_content = generate_html(
        dataset_status,
        knowledge_status
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        file.write(html_content)

    print("\n" + "=" * 65)
    print("KNOWLEDGE BASE GENERATION COMPLETED")
    print("=" * 65)

    print("\nGenerated file:")
    print(OUTPUT_PATH)

    print("\nDashboard sections:")
    print("1. Knowledge Base Overview")
    print("2. Problem Identification")
    print("3. AI and Data Science Techniques")
    print("4. Ontology Concepts")
    print("5. Semantic Relationships")
    print("6. Financial Knowledge Rules")
    print("7. Logical Propositions")
    print("8. Complete System Architecture Flowchart")
    print("9. AI Question-Processing Flowchart")
    print("10. Dataset and Knowledge Base Validation")

    if dataset_status["valid"] and knowledge_status["valid"]:
        print("\nSUCCESS: Both dataset and knowledge mappings passed validation.")
    elif knowledge_status["valid"]:
        print("\nSUCCESS: Knowledge mappings passed validation.")
        print("NOTE: Dataset validation needs attention or the dataset is unavailable.")
    else:
        print("\nWARNING: Review the validation messages above.")

    print("\nOpen knowledge_base.html in your browser to view the dashboard.")
    print("=" * 65)


if __name__ == "__main__":
    main()
