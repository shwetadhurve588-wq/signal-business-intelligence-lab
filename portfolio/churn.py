from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from portfolio.database import connect


FEATURE_SQL = """
WITH usage_ranked AS (
    SELECT customer_id, usage_month, data_gb, calls,
           ROW_NUMBER() OVER (
               PARTITION BY customer_id ORDER BY usage_month DESC
           ) AS month_rank,
           LAG(data_gb) OVER (
               PARTITION BY customer_id ORDER BY usage_month
           ) AS prior_month_data
    FROM monthly_usage
),
usage_rollup AS (
    SELECT customer_id,
           AVG(data_gb) AS avg_data_gb,
           MAX(data_gb) AS peak_data_gb,
           AVG(calls) AS avg_calls,
           AVG(data_gb - prior_month_data) AS avg_monthly_data_change,
           MAX(CASE WHEN month_rank = 1 THEN data_gb END) AS latest_data_gb
    FROM usage_ranked
    GROUP BY customer_id
),
payment_rollup AS (
    SELECT customer_id,
           AVG(amount) AS avg_payment,
           SUM(CASE WHEN status = 'late' THEN 1 ELSE 0 END) AS late_payments,
           COUNT(*) AS payment_count
    FROM payments
    GROUP BY customer_id
),
ticket_rollup AS (
    SELECT customer_id,
           COUNT(*) AS ticket_count,
           AVG(resolution_hours) AS avg_resolution_hours,
           SUM(CASE WHEN category = 'Cancellation' THEN 1 ELSE 0 END)
               AS cancellation_tickets
    FROM support_tickets
    GROUP BY customer_id
)
SELECT a.customer_id, a.contract_type, a.internet_service,
       a.paperless_billing, a.monthly_charge,
       CAST((julianday('2025-01-01') - julianday(a.signup_date)) / 30 AS INTEGER)
           AS tenure_months,
       COALESCE(u.avg_data_gb, 0) AS avg_data_gb,
       COALESCE(u.peak_data_gb, 0) AS peak_data_gb,
       COALESCE(u.avg_calls, 0) AS avg_calls,
       COALESCE(u.avg_monthly_data_change, 0) AS avg_monthly_data_change,
       COALESCE(u.latest_data_gb, 0) AS latest_data_gb,
       COALESCE(p.avg_payment, a.monthly_charge) AS avg_payment,
       COALESCE(p.late_payments, 0) AS late_payments,
       COALESCE(p.payment_count, 0) AS payment_count,
       COALESCE(t.ticket_count, 0) AS ticket_count,
       COALESCE(t.avg_resolution_hours, 0) AS avg_resolution_hours,
       COALESCE(t.cancellation_tickets, 0) AS cancellation_tickets,
       a.churned AS churned
FROM accounts a
LEFT JOIN usage_rollup u ON u.customer_id = a.customer_id
LEFT JOIN payment_rollup p ON p.customer_id = a.customer_id
LEFT JOIN ticket_rollup t ON t.customer_id = a.customer_id
"""

TARGET = "churned"
NUMERIC_FEATURES = [
    "paperless_billing",
    "monthly_charge",
    "tenure_months",
    "avg_data_gb",
    "peak_data_gb",
    "avg_calls",
    "avg_monthly_data_change",
    "latest_data_gb",
    "avg_payment",
    "late_payments",
    "payment_count",
    "ticket_count",
    "avg_resolution_hours",
    "cancellation_tickets",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service"]


def load_features(connection=None) -> pd.DataFrame:
    owns_connection = connection is None
    connection = connection or connect()
    try:
        return pd.read_sql_query(FEATURE_SQL, connection)
    finally:
        if owns_connection:
            connection.close()


def _pipeline(model_name: str, positive_weight: float) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    if model_name == "Logistic Regression":
        estimator = LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=41
        )
    elif model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=41,
        )
    else:
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            n_jobs=1,
            random_state=41,
        )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def run_churn_analysis(
    features: pd.DataFrame | None = None,
    lost_customer_value: float = 900.0,
    offer_cost: float = 60.0,
    retention_effectiveness: float = 0.30,
) -> dict[str, Any]:
    data = features if features is not None else load_features()
    if data[TARGET].nunique() != 2 or data[TARGET].value_counts().min() < 3:
        raise ValueError("Churn analysis needs at least three examples in each class.")
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET].astype(int)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=41)
    positive_weight = float((y == 0).sum() / (y == 1).sum())
    models = [
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
    ]
    score_rows = []
    fitted_candidates = {}
    for name in models:
        candidate = _pipeline(name, positive_weight)
        cv = cross_validate(
            candidate,
            X,
            y,
            cv=folds,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )
        fitted_candidates[name] = candidate
        score_rows.append(
            {
                "Model": name,
                "ROC-AUC": float(np.mean(cv["test_roc_auc"])),
                "PR-AUC": float(np.mean(cv["test_pr_auc"])),
                "ROC-AUC std": float(np.std(cv["test_roc_auc"])),
            }
        )
    model_scores = pd.DataFrame(score_rows).sort_values(
        "ROC-AUC", ascending=False
    ).reset_index(drop=True)
    winner = str(model_scores.iloc[0]["Model"])
    best_pipeline = fitted_candidates[winner]

    # Nested cross-validation keeps threshold selection separate from the final fit.
    calibrated_for_cv = CalibratedClassifierCV(
        estimator=clone(best_pipeline), method="sigmoid", cv=3
    )
    calibrated_oof = cross_val_predict(
        calibrated_for_cv,
        X,
        y,
        cv=folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    threshold_table = _threshold_costs(
        y.to_numpy(),
        calibrated_oof,
        lost_customer_value,
        offer_cost,
        retention_effectiveness,
    )
    optimal = threshold_table.sort_values("Expected cost").iloc[0]
    final_model = CalibratedClassifierCV(
        estimator=clone(best_pipeline), method="sigmoid", cv=3
    )
    final_model.fit(X, y)
    explain_model = clone(best_pipeline).fit(X, y)
    predictions = final_model.predict_proba(X)[:, 1]
    actual, predicted = calibration_curve(y, predictions, n_bins=8, strategy="quantile")
    savings = float(
        y.sum() * lost_customer_value - float(optimal["Expected cost"])
    )
    return {
        "features": data,
        "model_scores": model_scores,
        "winner": winner,
        "model": final_model,
        "explain_model": explain_model,
        "oof_probabilities": calibrated_oof,
        "thresholds": threshold_table,
        "threshold": float(optimal["Threshold"]),
        "expected_savings": savings,
        "calibration": pd.DataFrame(
            {"Predicted risk": predicted, "Observed churn": actual}
        ),
        "oof_roc_auc": float(roc_auc_score(y, calibrated_oof)),
        "oof_pr_auc": float(average_precision_score(y, calibrated_oof)),
        "cost_inputs": {
            "lost_customer_value": lost_customer_value,
            "offer_cost": offer_cost,
            "retention_effectiveness": retention_effectiveness,
        },
    }


def _threshold_costs(
    y: np.ndarray,
    probabilities: np.ndarray,
    lost_customer_value: float,
    offer_cost: float,
    retention_effectiveness: float,
) -> pd.DataFrame:
    if not 0 <= retention_effectiveness <= 1:
        raise ValueError("Retention effectiveness must be between 0 and 1.")
    rows = []
    for threshold in np.linspace(0.05, 0.95, 37):
        offer = probabilities >= threshold
        true_churn_contacted = int(np.sum((y == 1) & offer))
        missed_churn = int(np.sum((y == 1) & ~offer))
        expected_cost = (
            missed_churn * lost_customer_value
            + true_churn_contacted * (1 - retention_effectiveness) * lost_customer_value
            + int(offer.sum()) * offer_cost
        )
        rows.append(
            {
                "Threshold": float(threshold),
                "Offers": int(offer.sum()),
                "Expected cost": float(expected_cost),
            }
        )
    return pd.DataFrame(rows)


def shap_explanations(
    analysis: dict[str, Any], row_indices: list[int]
) -> tuple[list[str], np.ndarray]:
    import shap

    data = analysis["features"]
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    pipeline = analysis["explain_model"]
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    model = pipeline.named_steps["model"]
    background = transformed[: min(80, len(data))]
    explainer = shap.Explainer(model, background, feature_names=names)
    values = np.asarray(explainer(transformed[row_indices]).values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return names, values


def retention_recommendation(
    customer_id: int,
    top_drivers: list[tuple[str, float]],
    api_key: str | None = None,
    api_base_url: str | None = None,
    model: str | None = None,
) -> str:
    positive = [(name, value) for name, value in top_drivers if value > 0][:3]
    if not positive:
        return (
            "No individual SHAP driver increases risk noticeably. Review the calibrated "
            "risk score and recent service history before deciding whether to make an offer."
        )
    drivers = ", ".join(
        "%s (risk contribution %.3f)" % (name.replace("_", " "), value)
        for name, value in positive
    )
    api_key = (
        api_key
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if api_key:
        from portfolio.text_to_sql import call_llm

        return call_llm(
            "Write one concise, respectful customer-retention action. Use only "
            "these model drivers, avoid claiming certainty, and do not invent facts: "
            + drivers,
            api_key=api_key,
            api_base_url=api_base_url,
            model=model,
        )
    return (
        "Contact the customer with a tailored check-in, prioritizing %s. "
        "Offer a plan review or service support before suggesting a discount."
        % drivers
    )
