from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.pipeline import (
    CreditRiskPipeline,
    ModelType,
    PipelineMetadata,
    build_training_pipeline,
    class_imbalance_ratio,
    ensure_binary_target,
    infer_feature_types,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_FEATURE_COLUMNS = [
    "annual_income",
    "debt_to_income",
    "loan_amount",
    "credit_score",
    "num_recent_inquiries",
    "account_age_months",
    "prior_default",
    "transaction_amount",
    "device_risk_score",
    "loan_purpose",
    "employment_status",
    "ip_country",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a credit risk and fraud scoring model.")
    parser.add_argument("--data-path", type=Path, default=Path("data/credit_risk.csv"))
    parser.add_argument("--target-column", default="is_fraud_or_default")
    parser.add_argument("--output-path", type=Path, default=Path("models/credit_risk_pipeline.joblib"))
    parser.add_argument("--model-type", choices=["xgboost", "lightgbm"], default="xgboost")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--synthetic-rows", type=int, default=5000)
    parser.add_argument("--model-version", default="local")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = parse_args()
    pipeline = train_credit_risk_model(
        data_path=args.data_path,
        target_column=args.target_column,
        output_path=args.output_path,
        model_type=args.model_type,
        test_size=args.test_size,
        random_state=args.random_state,
        synthetic_rows=args.synthetic_rows,
        model_version=args.model_version,
    )
    LOGGER.info("training_complete", extra={"metrics": pipeline.metadata.training_metrics})


def train_credit_risk_model(
    data_path: Path,
    target_column: str,
    output_path: Path,
    model_type: ModelType,
    test_size: float,
    random_state: int,
    synthetic_rows: int,
    model_version: str,
) -> CreditRiskPipeline:
    frame = load_training_frame(data_path, target_column, synthetic_rows, random_state)

    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' is missing from training data.")

    target = ensure_binary_target(frame[target_column])
    feature_columns = [column for column in frame.columns if column != target_column]
    numeric_features, categorical_features = infer_feature_types(frame, feature_columns)
    imbalance_ratio = class_imbalance_ratio(target)

    train_x, valid_x, train_y, valid_y = train_test_split(
        frame.loc[:, feature_columns],
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )

    estimator = build_training_pipeline(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        model_type=model_type,
        class_imbalance_ratio=imbalance_ratio,
        random_state=random_state,
    )
    estimator.fit(train_x, train_y)

    valid_probabilities = estimator.predict_proba(valid_x)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(valid_y, valid_probabilities)),
        "average_precision": float(average_precision_score(valid_y, valid_probabilities)),
        "positive_rate": float(target.mean()),
        "class_imbalance_ratio": float(imbalance_ratio),
    }

    wrapped = CreditRiskPipeline(
        estimator=estimator,
        metadata=PipelineMetadata(
            target_column=target_column,
            feature_columns=feature_columns,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            model_type=model_type,
            training_metrics=metrics,
            model_version=model_version,
        ),
    )
    wrapped.save(output_path)
    return wrapped


def load_training_frame(
    data_path: Path,
    target_column: str,
    synthetic_rows: int,
    random_state: int,
) -> pd.DataFrame:
    if data_path.exists():
        LOGGER.info("loading_training_data", extra={"path": str(data_path)})
        return pd.read_csv(data_path)

    LOGGER.warning(
        "training_data_not_found_generating_synthetic_sample",
        extra={"path": str(data_path), "rows": synthetic_rows},
    )
    frame = generate_synthetic_credit_data(synthetic_rows, random_state)
    if target_column != "is_fraud_or_default":
        frame = frame.rename(columns={"is_fraud_or_default": target_column})
    return frame


def generate_synthetic_credit_data(rows: int, random_state: int) -> pd.DataFrame:
    if rows < 200:
        raise ValueError("Synthetic training requires at least 200 rows.")

    rng = np.random.default_rng(random_state)
    annual_income = np.clip(rng.normal(85000, 42000, rows), 18000, 350000)
    debt_to_income = np.clip(rng.beta(2.0, 5.0, rows), 0.01, 0.95)
    loan_amount = np.clip(rng.normal(25000, 14000, rows), 1000, 120000)
    credit_score = np.clip(rng.normal(680, 75, rows), 300, 850)
    recent_inquiries = rng.poisson(1.2, rows)
    account_age = np.clip(rng.normal(72, 48, rows), 1, 360)
    prior_default = rng.binomial(1, 0.08, rows)
    transaction_amount = np.clip(rng.lognormal(7.4, 0.7, rows), 25, 25000)
    device_risk_score = np.clip(rng.beta(1.4, 6.0, rows), 0.0, 1.0)
    loan_purpose = rng.choice(
        ["auto", "business", "debt_consolidation", "education", "home_improvement"],
        size=rows,
        p=[0.21, 0.14, 0.36, 0.12, 0.17],
    )
    employment_status = rng.choice(
        ["employed", "self_employed", "contract", "unemployed"],
        size=rows,
        p=[0.66, 0.14, 0.15, 0.05],
    )
    ip_country = rng.choice(["US", "CA", "GB", "NG", "BR", "IN"], size=rows, p=[0.66, 0.09, 0.08, 0.05, 0.05, 0.07])

    logit = (
        -5.0
        + 3.6 * debt_to_income
        + 0.000018 * loan_amount
        - 0.006 * (credit_score - 650)
        + 0.34 * recent_inquiries
        - 0.006 * account_age
        + 1.45 * prior_default
        + 1.9 * device_risk_score
        + 0.000035 * transaction_amount
        + np.where(employment_status == "unemployed", 1.1, 0.0)
        + np.where(employment_status == "contract", 0.32, 0.0)
        + np.where(loan_purpose == "business", 0.22, 0.0)
        + np.where(ip_country != "US", 0.18, 0.0)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            "annual_income": annual_income.round(2),
            "debt_to_income": debt_to_income.round(4),
            "loan_amount": loan_amount.round(2),
            "credit_score": credit_score.round().astype(int),
            "num_recent_inquiries": recent_inquiries.astype(int),
            "account_age_months": account_age.round().astype(int),
            "prior_default": prior_default.astype(int),
            "transaction_amount": transaction_amount.round(2),
            "device_risk_score": device_risk_score.round(4),
            "loan_purpose": loan_purpose,
            "employment_status": employment_status,
            "ip_country": ip_country,
            "is_fraud_or_default": target.astype(int),
        }
    )

    dirty_rows = rng.choice(frame.index, size=max(1, rows // 80), replace=False)
    frame.loc[dirty_rows, "annual_income"] = np.nan
    frame.loc[dirty_rows[: max(1, len(dirty_rows) // 2)], "employment_status"] = None
    return frame


if __name__ == "__main__":
    main()
