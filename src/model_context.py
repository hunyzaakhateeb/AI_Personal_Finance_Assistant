"""Read existing model artifacts and describe variation within one private profile."""

import numpy as np
import pandas as pd

from .storage import open_financial_csv, protected_path

PCA_FEATURES = {
    "monthly_income": "income",
    "monthly_expense_total": "expenses",
    "actual_savings": "savings",
    "debt_to_income_ratio": "debt-to-income",
    "emergency_fund": "emergency reserve",
}


def forecast_rows(path):
    if not protected_path(path).exists():
        return []
    import csv

    with open_financial_csv(path) as stream:
        return list(csv.DictReader(stream))


def profile_pca(profile):
    """Return variance explained and magnitude-based feature loadings."""
    values = profile.reindex(columns=PCA_FEATURES).apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 3:
        return None
    scales = values.std(ddof=0)
    varying = scales[scales > 0].index
    if len(varying) < 2:
        return None
    standardized = (values[varying] - values[varying].mean()) / scales[varying]
    _, singular, loadings = np.linalg.svd(standardized.to_numpy(), full_matrices=False)
    weights = singular**2
    leaders = np.argsort(-np.abs(loadings[0]), kind="stable")[:2]
    return float(weights[0] / weights.sum()), [PCA_FEATURES[varying[i]] for i in leaders]
