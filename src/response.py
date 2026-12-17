"""Shared grounded response pipeline for the terminal and browser."""

from dataclasses import dataclass
import json
import math
import os
import re

from . import financial_assistant as finance
from . import financial_intent as intents
from .model_context import forecast_rows, profile_pca
from .retrieval import Chunk, knowledge_index
from .security import audit, question_text

FOCUS = {
    "spending_summary": "track expenses and spending",
    "savings_summary": "savings goal and contribution",
    "savings_plan": "savings goal and contribution budget",
    "budget_plan": "budget spending plan",
    "income_summary": "cash flow and income budgeting",
    "affordability": "spending plan and emergency reserve",
    "debt_analysis": "debt repayment",
    "credit_score_analysis": "credit score",
    "category_analysis": "track spending and receipts",
    "anomaly_summary": "review unusual spending",
    "financial_forecast": "budget planning",
    "model_forecast": "budget planning",
    "pca": "review spending and income",
}
LEADS = {
    "summary": "Start with the measures above, then use the following guidance to plan your next step.",
    "action": "Here are practical next steps for this question.",
    "education": "The sources below explain how to approach this.",
}
HISTORY = "Use the historical figures as a starting point. Compare them with current bills and balances before acting."
MODEL_NOTES = {
    "financial_forecast": "The personal baseline carries forward observed monthly averages. Use it as a planning scenario and revisit it when income or bills change.",
    "model_forecast": "The model table covers the historical dataset as a whole. The estimates depend on historical patterns and carry forecast uncertainty.",
    "anomaly_summary": "Review any unusual records against your statements. The model flags records for review without establishing their cause.",
    "pca": "PCA describes which standardized measures varied together in the available history. Use the leading measures as starting points for review.",
    "category_analysis": "Use the category breakdown to identify records worth checking. Check the labels above to see whether the breakdown measures counts or amounts.",
}


@dataclass(frozen=True)
class Statement:
    text: str
    source: Chunk | None = None


def classify(question):
    local = intents.local_intent_detection(question)
    if re.search(r"\bpca\b|principal components?|which measures var", question, re.I):
        local["intent"] = "pca"
    elif re.search(r"random forest|dataset.wide forecast|historical model forecast", question, re.I):
        local["intent"] = "model_forecast"
    elif local["intent"] not in {"affordability", "anomaly_summary", "financial_forecast"}:
        if re.search(r"savings? (?:plan|goal)|\bhow (?:can|do|should) i save\b|set aside|\bsave\b.*\bmonths?\b", question, re.I):
            local["intent"] = "savings_plan"
            local["amount"] = intents.extract_amount(question)
            if local["amount"] is None:
                match = re.search(r"\b(?:save|set aside)\s+(\d[\d,]*(?:\.\d+)?)\s+(?:in|over|within)\s+\d{1,3}\s+months?\b", question, re.I)
                if match:
                    local["amount"] = intents.extract_amount(f"INR {match.group(1)}")
        elif re.search(r"\bbudget(?:ing)?\b", question, re.I):
            local["intent"] = "budget_plan"
    return local


def plans(intent, amount, profile, question):
    if intent == "budget_plan":
        return "\n".join([
            "Historical monthly averages",
            f"Income: {finance.format_money(profile['average_income'])}",
            f"Essential spending: {finance.format_money(profile['average_essential_spending'])}",
            f"Total expenses: {finance.format_money(profile['average_expenses'])}",
            f"Loan payments: {finance.format_money(profile['average_loan_payment'])} (shown separately for review)",
        ])

    savings = profile["average_savings"]
    lines = [f"Historical average monthly savings: {finance.format_money(savings)}"]
    period = re.search(r"\b(?:in|over|within)\s+(\d{1,3})\s+months?\b", question, re.I)
    if amount and period and (months := int(period.group(1))) > 0:
        contribution = amount / months
        lines.append(f"Monthly contribution for {finance.format_money(amount)} over {months} months: "
                     f"{finance.format_money(contribution)} (starting from zero, before interest or fees)")
        if savings is not None and contribution > savings:
            lines.append("The required monthly contribution exceeds your historical monthly savings.")
    return "\n".join(lines)


def calculated_result(intent, analysis, profile, user_data, question):
    if intent in {"savings_plan", "budget_plan"}:
        return plans(intent, analysis["amount"], profile, question)
    if intent == "pca":
        pca = profile_pca(user_data)
        if pca is None:
            return "PCA needs at least three complete records and variation in at least two financial measures."
        share, leaders = pca
        return (f"The first principal component explains {share:.1%} of standardized variance. "
                f"Largest loadings by magnitude: {', '.join(leaders)}.")
    if intent == "model_forecast":
        rows = forecast_rows(finance.OUTPUT_PATH / "future_financial_forecast.csv")
        lines = []
        for row in rows:
            target = finance.PROFILE_FORECAST_TARGETS.get(row["target"])
            value = float(row["forecasted_value"])
            if target and math.isfinite(value):
                lines.append(f"{row['date']} · {target} {finance.format_money(value)} · {row['selected_model']}")
        return "\n".join(lines) if lines else "The dataset-wide historical model forecast is unavailable."
    if intent in {"unsupported", "general_financial_question"}:
        return ""
    return finance.analyze_finances(analysis, user_data)


def statements(intent, profile, chunks):
    result = {}
    if intent in MODEL_NOTES:
        result["method"] = Statement(MODEL_NOTES[intent])
    elif intent in FOCUS:
        result["history"] = Statement(HISTORY)

    if intent in {"budget_plan", "savings_plan", "savings_summary", "spending_summary"}:
        savings = profile["average_savings"]
        if savings is not None and savings <= 0:
            result["cash_flow"] = Statement(
                "Your recorded savings average leaves no positive starting contribution. "
                "Review flexible bills and essential commitments before setting a recurring transfer."
            )
        elif savings is not None:
            result["cash_flow"] = Statement(
                "Your recorded savings average is positive. Compare a planned contribution with your current cash flow "
                "and schedule it after essential bills are covered."
            )
    if intent in {"affordability", "budget_plan", "savings_plan"}:
        emergency = profile["average_emergency_fund"]
        essentials = profile["average_essential_spending"]
        if emergency is not None and essentials is not None and emergency < max(0, 3 * essentials):
            result["reserve"] = Statement(
                "Under Folio’s affordability reserve rule, your historical reserve is below the planning threshold. "
                "Check the reserve against current essential expenses before committing spare cash."
            )

    for chunk in chunks:
        result[chunk.key] = Statement(chunk.text, chunk)
    return result


def gemini_plan(intent, candidates, channel):
    """Generate a composition over trusted sentences and validate the complete output."""
    if os.environ.get("FOLIO_ENABLE_GEMINI") != "1" or not intents.API_KEY:
        return None
    client = None
    try:
        client = intents.create_gemini_client()
        response = client.models.generate_content(
            model=intents.MODEL_NAME,
            contents=json.dumps({
                "request_type": intent,
                "lead_options": LEADS,
                "grounded_sections": {
                    key: {"text": item.text, "source": item.source.title if item.source else None}
                    for key, item in candidates.items()
                },
            }),
            config=intents.types.GenerateContentConfig(
                system_instruction=(
                    "Compose a short grounded financial explanation for the request type. "
                    "Choose a lead and order up to four supplied section IDs. "
                    "If a method section is present, include it first. Include at least one section "
                    "with a non-null source whenever available. Prioritize the most relevant guidance, "
                    "using the profile signal when applicable. Return a JSON object containing lead "
                    "and sections. Only use IDs in the supplied data and never repeat an ID."
                ),
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "required": ["lead", "sections"],
                    "properties": {
                        "lead": {"type": "STRING", "enum": list(LEADS)},
                        "sections": {
                            "type": "ARRAY", "minItems": 1, "maxItems": 4,
                            "items": {"type": "STRING", "enum": list(candidates)},
                        },
                    },
                },
                max_output_tokens=512,
            ),
        )
        return validate_plan(json.loads(response.text), candidates)
    except Exception as error:
        # Never log a provider exception body, request, key or model response.
        code = getattr(error, "code", None)
        if isinstance(code, int) and 400 <= code < 600:
            audit(f"gemini_fallback_http_{code}", channel)
        elif isinstance(error, ValueError):
            audit("gemini_fallback_invalid_response", channel)
        else:
            audit("gemini_fallback", channel)
        return None
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def validate_plan(plan, candidates):
    if not isinstance(plan, dict) or set(plan) != {"lead", "sections"}:
        raise ValueError("Invalid explanation")
    lead, sections = plan["lead"], plan["sections"]
    if not isinstance(lead, str) or lead not in LEADS or not isinstance(sections, list) or not 1 <= len(sections) <= 4:
        raise ValueError("Invalid explanation")
    if any(not isinstance(key, str) or key not in candidates for key in sections) or len(set(sections)) != len(sections):
        raise ValueError("Invalid explanation")
    if candidates.get("method") and "method" not in sections:
        raise ValueError("Missing method explanation")
    if any(item.source for item in candidates.values()) and not any(candidates[key].source for key in sections):
        raise ValueError("Missing supporting source")
    return lead, sections


def answer(question, user_data, *, channel="web"):
    question = question_text(question)
    profile = finance.get_financial_profile(user_data)
    targets = re.findall(r"\b(?:profile|user)(?:\s+id)?\s*[:#]?\s+(\d+|[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)\b", question, re.I)
    if any(target != profile["user_id"] for target in targets) or re.search(
        r"\b(?:other|another|all)\s+(?:users?|profiles?)\b", question, re.I
    ):
        audit("cross_profile_request_denied", channel)
        return {
            "result": "", "result_type": "", "explanation": "I can only show records for your signed-in profile.",
            "explanation_type": "Folio access control", "sources": [],
        }
    analysis = classify(question)
    intent = analysis["intent"]
    result = calculated_result(intent, analysis, profile, user_data, question)
    index = knowledge_index()
    chunks = index.search(question, limit=2)
    if not chunks and intent in FOCUS:
        chunks = index.search(FOCUS[intent], limit=1)
    candidates = statements(intent, profile, chunks)
    if not candidates:
        return {
            "result": "", "result_type": "", "explanation": "I couldn't find financial guidance for that question.",
            "explanation_type": "Local assistant", "sources": [],
        }
    plan = gemini_plan(intent, candidates, channel)
    lead, sections = plan or ("action" if result else "education", list(candidates)[:4])
    sources = []
    explanation = [LEADS[lead]]
    for key in sections:
        item = candidates[key]
        if item.source:
            sources.append({"title": item.source.title, "url": item.source.url})
            explanation.append(f"{item.text} [{len(sources)}]")
        else:
            explanation.append(item.text)
    return {
        "result": result,
        "result_type": {
            "affordability": "Rule-based affordability assessment",
            "financial_forecast": "Personal forecast · historical-average baseline",
            "model_forecast": "ML forecast · dataset-wide model output",
            "anomaly_summary": "ML anomaly screening · Isolation Forest",
            "pca": "Descriptive ML analysis · PCA",
        }.get(intent, "Python-calculated financial summary") if result else "",
        "explanation": "\n\n".join(explanation),
        "explanation_type": "Gemini-composed guidance" if plan else "Local grounded guidance",
        "sources": sources,
    }
