import os
import math
import json
import re
import warnings
from pathlib import Path

try:
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
except ImportError:
    genai = None


# ============================================================
# SUPPRESS UNNECESSARY GOOGLE GENAI AFC WARNING
# ============================================================

warnings.filterwarnings(
    "ignore",
    message=r"Direct use of automatic function calling.*",
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if genai is not None:
    load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY") if genai is not None else None

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)


# ============================================================
# GEMINI TIMEOUT
# ============================================================
#
# Google requires a minimum deadline of 10 seconds.
#
# 12 seconds gives Gemini enough time to respond while
# preventing the application from hanging for several minutes.
# ============================================================

GEMINI_TIMEOUT_MS = 12000


# ============================================================
# ALLOWED INTENTS
# ============================================================

ALLOWED_INTENTS = {
    "spending_summary",
    "savings_summary",
    "category_analysis",
    "anomaly_summary",
    "financial_forecast",
    "affordability",
    "income_summary",
    "debt_analysis",
    "credit_score_analysis",
    "general_financial_question",
    "unsupported"
}


# ============================================================
# CREATE GEMINI CLIENT
# ============================================================

def create_gemini_client():

    if not API_KEY:
        return None

    http_options = types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=1
        )
    )

    return genai.Client(
        api_key=API_KEY,
        http_options=http_options
    )


# ============================================================
# EXTRACT AMOUNT LOCALLY
# ============================================================

def extract_amount(text, *, allow_unmarked_price=False):

    patterns = [
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)",
        r"([\d,]+(?:\.\d+)?)\s*(?:rupees|rs\.?|inr)"
    ]
    if allow_unmarked_price:
        # Use the workspace currency (INR) when a price is stated without a currency.
        patterns.append(
            r"\b(?:costs?|priced at|price is|worth)\s+"
            r"(?:(?:around|about|roughly|approximately)\s+)?"
            r"(\d[\d,]*(?:\.\d+)?)(?![\w,]|\.\d|\s*[%$€£])"
            r"(?!\s+(?:usd|eur|gbp|dollars?|euros?|pounds?|thousand|lakh|crore)\b)"
        )

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            value = (
                match.group(1)
                .replace(",", "")
            )

            try:
                amount = float(value)
                return amount if math.isfinite(amount) and amount > 0 else None

            except ValueError:
                pass

    return None


# ============================================================
# EXTRACT TIME PERIOD LOCALLY
# ============================================================

def extract_time_period(text):

    lower_text = text.lower()

    if "next month" in lower_text:
        return "next month"

    if "this month" in lower_text:
        return "this month"

    if "next year" in lower_text:
        return "next year"

    if "this year" in lower_text:
        return "this year"

    if "last month" in lower_text:
        return "last month"

    if "last year" in lower_text:
        return "last year"

    if "weekly" in lower_text:
        return "weekly"

    if "monthly" in lower_text:
        return "monthly"

    if "yearly" in lower_text:
        return "yearly"

    return None


# ============================================================
# EXTRACT CATEGORY LOCALLY
# ============================================================

def extract_category(text):

    lower_text = text.lower()

    categories = [
        "food",
        "groceries",
        "shopping",
        "transport",
        "transportation",
        "rent",
        "education",
        "entertainment",
        "health",
        "healthcare",
        "utilities",
        "bills",
        "travel",
        "insurance",
        "loan",
        "loans",
        "investment",
        "investments"
    ]

    for category in categories:

        if category in lower_text:
            return category

    return None


# ============================================================
# LOCAL INTENT DETECTION
# ============================================================

def local_intent_detection(user_question):

    question = user_question.strip()

    lower_question = question.lower()

    time_period = extract_time_period(
        question
    )

    category = extract_category(
        question
    )

    # --------------------------------------------------------
    # AFFORDABILITY
    # --------------------------------------------------------

    affordability_words = [
        "afford",
        "affordable",
        "can i buy",
        "can i purchase",
        "should i buy",
        "should i purchase",
        "worth buying",
        "buy this",
        "purchase this"
    ]

    if any(
        word in lower_question
        for word in affordability_words
    ):

        return {
            "intent": "affordability",
            "amount": extract_amount(question, allow_unmarked_price=True),
            "time_period": time_period,
            "category": category,
            "question": question
        }

    amount = extract_amount(question)

    # --------------------------------------------------------
    # ANOMALY
    # --------------------------------------------------------

    anomaly_words = [
        "anomaly",
        "anomalies",
        "unusual",
        "unusual records",
        "abnormal",
        "suspicious",
        "outlier",
        "outliers",
        "fraud"
    ]

    if any(
        word in lower_question
        for word in anomaly_words
    ):

        return {
            "intent": "anomaly_summary",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # CREDIT SCORE
    # --------------------------------------------------------

    credit_words = [
        "credit score",
        "credit rating",
        "credit"
    ]

    if any(
        word in lower_question
        for word in credit_words
    ):

        return {
            "intent": "credit_score_analysis",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # DEBT
    # --------------------------------------------------------

    debt_words = [
        "debt",
        "loan",
        "loans",
        "debt to income",
        "dti",
        "loan payment",
        "borrow"
    ]

    if any(
        word in lower_question
        for word in debt_words
    ):

        return {
            "intent": "debt_analysis",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # FORECAST
    # --------------------------------------------------------

    forecast_words = [
        "forecast",
        "forecasting",
        "predict",
        "prediction",
        "future",
        "next month income",
        "next month expense",
        "next month savings",
        "future income",
        "future expense",
        "future savings"
    ]

    asks_for_next_month = time_period == "next month" and re.search(
        r"\b(?:income|earn|expenses?|spend|spending|save|savings)\b",
        lower_question,
    )
    if asks_for_next_month or any(word in lower_question for word in forecast_words):

        return {
            "intent": "financial_forecast",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # CATEGORY ANALYSIS
    # --------------------------------------------------------

    category_words = [
        "category",
        "categories",
        "spending by category",
        "expense by category",
        "expenses by category",
        "which category",
        "most spending",
        "highest spending",
        "lowest spending"
    ]

    if any(
        word in lower_question
        for word in category_words
    ):

        return {
            "intent": "category_analysis",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # SAVINGS
    # --------------------------------------------------------

    savings_words = [
        "saving",
        "savings",
        "save",
        "saved",
        "how much do i save",
        "how much can i save",
        "savings rate"
    ]

    if any(
        word in lower_question
        for word in savings_words
    ):

        return {
            "intent": "savings_summary",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # EXPENSE / SPENDING
    # --------------------------------------------------------

    spending_words = [
        "expense",
        "expenses",
        "spending",
        "spend",
        "spent",
        "monthly expense",
        "monthly expenses",
        "average expense",
        "average expenses",
        "essential spending"
    ]

    if any(
        word in lower_question
        for word in spending_words
    ):

        return {
            "intent": "spending_summary",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # INCOME
    # --------------------------------------------------------

    income_words = [
        "income",
        "salary",
        "earnings",
        "earned",
        "monthly income",
        "average income"
    ]

    if any(
        word in lower_question
        for word in income_words
    ):

        return {
            "intent": "income_summary",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # GENERAL FINANCIAL QUESTION
    # --------------------------------------------------------

    general_words = [
        "financial",
        "finance",
        "money",
        "budget",
        "budgeting",
        "investment",
        "invest",
        "financial planning"
    ]

    if any(
        word in lower_question
        for word in general_words
    ):

        return {
            "intent": "general_financial_question",
            "amount": amount,
            "time_period": time_period,
            "category": category,
            "question": question
        }

    # --------------------------------------------------------
    # UNSUPPORTED
    # --------------------------------------------------------

    return {
        "intent": "unsupported",
        "amount": amount,
        "time_period": time_period,
        "category": category,
        "question": question
    }


# ============================================================
# CLEAN GEMINI JSON RESPONSE
# ============================================================

def clean_json_response(response_text):

    if not response_text:
        return None

    text = response_text.strip()

    text = re.sub(
        r"^```json\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"^```\s*",
        "",
        text
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    try:

        return json.loads(text)

    except json.JSONDecodeError:

        return None


# ============================================================
# VALIDATE GEMINI RESULT
# ============================================================

def validate_intent_result(
    result,
    original_question
):

    if not isinstance(
        result,
        dict
    ):
        return None

    intent = result.get(
        "intent"
    )

    if not isinstance(intent, str) or intent not in ALLOWED_INTENTS:
        return None

    result = {
        "intent": intent,
        "question": original_question,
        "amount": extract_amount(original_question, allow_unmarked_price=intent == "affordability"),
        "time_period": extract_time_period(original_question),
        "category": extract_category(original_question),
    }

    return result


# ============================================================
# DETECT FINANCIAL INTENT
# ============================================================

def detect_financial_intent(
    user_question
):

    question = user_question.strip()

    if not question:

        return {
            "intent": "unsupported",
            "amount": None,
            "time_period": None,
            "category": None,
            "question": question
        }

    # --------------------------------------------------------
    # TRY GEMINI FIRST
    # --------------------------------------------------------

    if API_KEY and os.getenv("FOLIO_ENABLE_GEMINI") == "1":

        client = None

        try:

            client = create_gemini_client()

            # Share a restricted financial vocabulary instead of arbitrary user text.
            allowed = set("""
                afford affordable anomaly anomalies average budget buy can categories category credit debt
                earnings expense expenses forecast future income investment last loan month monthly next
                outlier outliers personal predict purchase salary save savings score spend spending
                suspicious this transaction unusual week weekly year yearly
            """.split())
            topic_words = " ".join(word for word in re.findall(r"[a-z]+", question.lower()) if word in allowed)
            if not topic_words:
                return local_intent_detection(question)
            prompt = f"""
You are the intent detection component of an AI Personal Finance Assistant.

FINANCIAL KEYWORDS FROM THE QUESTION:
{topic_words}

Identify the single best financial intent.

Allowed intents:

1. spending_summary
2. savings_summary
3. category_analysis
4. anomaly_summary
5. financial_forecast
6. affordability
7. income_summary
8. debt_analysis
9. credit_score_analysis
10. general_financial_question
11. unsupported

Return ONLY valid JSON.

Required JSON format:

{{
    "intent": "one_allowed_intent",
    "amount": null,
    "time_period": null,
    "category": null
}}

Rules:

- Extract a purchase amount if the question contains one.
- Do not invent an amount.
- Extract time period when clearly stated.
- Extract category when clearly stated.
- Do not invent category information.
- "How much do I save?" means savings_summary.
- "What are my average monthly expenses?" means spending_summary.
- "What is my credit score?" means credit_score_analysis.
- "Can I afford a phone worth Rs. 50000?" means affordability.
- "Which category has the most records?" means category_analysis.
- "Are there unusual financial records?" means anomaly_summary.
"""

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=200,
                    response_mime_type="application/json"
                )
            )

            parsed_result = clean_json_response(
                response.text
                if response
                else ""
            )

            validated_result = (
                validate_intent_result(
                    parsed_result,
                    question
                )
            )

            if validated_result is not None:

                return validated_result

        except Exception:

            print(
                "\nGemini intent detection unavailable."
            )

            print(
                "Using local intent detection instead."
            )

        finally:

            if client is not None:

                try:
                    client.close()

                except Exception:
                    pass

    # --------------------------------------------------------
    # LOCAL FALLBACK
    # --------------------------------------------------------

    return local_intent_detection(
        question
    )


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(result):

    print("\n" + "=" * 60)
    print("FINANCIAL INTENT DETECTION")
    print("=" * 60)

    print(
        "Intent:",
        result.get("intent")
    )

    print(
        "Amount:",
        result.get("amount")
    )

    print(
        "Time period:",
        result.get("time_period")
    )

    print(
        "Category:",
        result.get("category")
    )

    print(
        "Question:",
        result.get("question")
    )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("FINANCIAL INTENT DETECTOR TEST")
    print("=" * 60)

    while True:

        try:

            question = input(
                "\nEnter a financial question "
                "(or type exit): "
            ).strip()

        except (
            KeyboardInterrupt,
            EOFError
        ):

            print("\nExiting...")
            break

        if question.lower() in {
            "exit",
            "quit",
            "0"
        }:

            print("Exiting...")
            break

        if not question:
            continue

        result = detect_financial_intent(
            question
        )

        display_result(
            result
        )