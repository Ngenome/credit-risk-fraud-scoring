from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ModelType = Literal["xgboost", "lightgbm"]

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineMetadata:
    """Training-time schema and quality metadata persisted with the model."""

    target_column: str
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    model_type: ModelType
    positive_label: int = 1
    threshold: float = 0.5
    training_metrics: dict[str, float] = field(default_factory=dict)
    model_version: str = "local"


@dataclass(slots=True)
class CreditRiskPipeline:
    """Serializable inference wrapper that keeps preprocessing and model coupled."""

    estimator: Pipeline
    metadata: PipelineMetadata

    def predict_proba(self, records: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> np.ndarray:
        frame = self._records_to_frame(records)
        probabilities = self.estimator.predict_proba(frame)[:, 1]
        return probabilities.astype(float)

    def predict(self, records: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> np.ndarray:
        probabilities = self.predict_proba(records)
        return (probabilities >= self.metadata.threshold).astype(int)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        LOGGER.info("saved_credit_risk_pipeline", extra={"path": str(target)})

    @classmethod
    def load(cls, path: str | Path) -> "CreditRiskPipeline":
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(loaded).__name__}")
        return loaded

    def _records_to_frame(
        self, records: Mapping[str, Any] | Sequence[Mapping[str, Any]]
    ) -> pd.DataFrame:
        if isinstance(records, Mapping):
            frame = pd.DataFrame([records])
        else:
            frame = pd.DataFrame(list(records))

        if frame.empty:
            raise ValueError("At least one input record is required.")

        missing = sorted(set(self.metadata.feature_columns) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        return frame.loc[:, self.metadata.feature_columns]


def build_training_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    model_type: ModelType,
    class_imbalance_ratio: float,
    random_state: int,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                list(numeric_features),
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", _make_one_hot_encoder()),
                    ]
                ),
                list(categorical_features),
            ),
        ],
        remainder="drop",
    )

    classifier = _build_classifier(
        model_type=model_type,
        class_imbalance_ratio=class_imbalance_ratio,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


def infer_feature_types(frame: pd.DataFrame, feature_columns: Iterable[str]) -> tuple[list[str], list[str]]:
    numeric_features: list[str] = []
    categorical_features: list[str] = []

    for column in feature_columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            numeric_features.append(column)
        else:
            categorical_features.append(column)

    if not numeric_features and not categorical_features:
        raise ValueError("No usable feature columns were found.")

    return numeric_features, categorical_features


def class_imbalance_ratio(target: pd.Series) -> float:
    positives = int((target == 1).sum())
    negatives = int((target == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Binary target must contain at least one positive and one negative row.")
    return float(negatives / positives)


def ensure_binary_target(target: pd.Series) -> pd.Series:
    cleaned = target.dropna()
    unique_values = sorted(cleaned.unique().tolist())
    if set(unique_values).issubset({0, 1, False, True}):
        return target.astype(int)

    if len(unique_values) != 2:
        raise ValueError(f"Target must be binary, found values: {unique_values}")

    mapping = {unique_values[0]: 0, unique_values[1]: 1}
    LOGGER.warning("mapping_binary_target", extra={"mapping": mapping})
    return target.map(mapping).astype(int)


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _build_classifier(
    model_type: ModelType,
    class_imbalance_ratio: float,
    random_state: int,
) -> Any:
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
            scale_pos_weight=class_imbalance_ratio,
        )

    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=-1,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary",
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )

    raise ValueError(f"Unsupported model type: {model_type}")
