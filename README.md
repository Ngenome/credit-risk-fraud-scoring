# Credit Risk and Fraud Scoring

A production-oriented tabular classifier for credit default and fraud risk. The project keeps feature preprocessing, model training, API inference, and Redis score caching separated so the same transformations are used in training and serving.

## Architecture

- `src/train.py` loads a CSV, validates the binary target, imputes missing values, encodes categoricals, handles class imbalance, trains an XGBoost or LightGBM classifier, and writes a serialized pipeline to `models/credit_risk_pipeline.joblib`.
- `src/pipeline.py` owns the reusable preprocessing/model wrapper. It persists the feature schema, numeric/categorical split, model type, validation metrics, and model version with the estimator.
- `app/main.py` exposes a FastAPI service with Pydantic validation for applicant and transaction profiles.
- `app/cache.py` wraps Redis score caching. Repeated profiles are hashed into stable cache keys and served without recomputing the model.

## Training

Install dependencies, then train with either a real CSV or the synthetic fallback sample:

```bash
pip install -r requirements.txt
python -m src.train --model-type xgboost --model-version v1
```

To train on real data:

```bash
python -m src.train \
  --data-path data/credit_risk.csv \
  --target-column is_fraud_or_default \
  --output-path models/credit_risk_pipeline.joblib \
  --model-type lightgbm \
  --model-version 2026-06-21
```

The expected default features are:

```text
annual_income, debt_to_income, loan_amount, credit_score,
num_recent_inquiries, account_age_months, prior_default,
transaction_amount, device_risk_score, loan_purpose,
employment_status, ip_country
```

## Feature Engineering Strategy

The pipeline treats continuous credit, transaction, and behavioral fields as numeric inputs and categorical business descriptors as one-hot encoded inputs. Numeric fields use median imputation, which is robust to skewed financial distributions. Categorical fields use most-frequent imputation and `handle_unknown="ignore"` so new but valid categories do not crash online inference.

Class imbalance is handled at the model layer. XGBoost receives `scale_pos_weight = negative_count / positive_count`, while LightGBM uses balanced class weights. This makes rare fraud/default events more visible without duplicating rows or permanently changing the data distribution.

## Serving

Train the model first, then start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "annual_income": 82000,
    "debt_to_income": 0.31,
    "loan_amount": 22000,
    "credit_score": 688,
    "num_recent_inquiries": 2,
    "account_age_months": 64,
    "prior_default": 0,
    "transaction_amount": 1800,
    "device_risk_score": 0.18,
    "loan_purpose": "debt_consolidation",
    "employment_status": "employed",
    "ip_country": "US"
  }'
```

To enable Redis caching:

```bash
export REDIS_URL=redis://localhost:6379/0
export PREDICTION_CACHE_TTL_SECONDS=300
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Cache keys are SHA-256 hashes of canonicalized input profiles. The response includes `cached: true` when a score is served from Redis.

## Operational Efficiency

Tree ensembles are strong defaults for tabular risk systems because they capture non-linear feature interactions, tolerate mixed feature types after light preprocessing, and train efficiently on CPUs. For structured financial data, they usually reach high accuracy without the feature scaling, accelerator dependency, and longer iteration cycles common in deep learning systems.

XGBoost and LightGBM also expose mature controls for class imbalance, missing data behavior, monotonic constraints if needed, and fast batch scoring. That makes them easier to operate for latency-sensitive credit and fraud scoring workloads where input rows are independent and the primary requirement is reliable probability ranking.

## Production Notes

- Keep the API feature schema aligned with the trained model metadata.
- Version every saved model with `--model-version` and record the training dataset snapshot externally.
- Monitor ROC AUC, average precision, score distribution drift, cache hit rate, and API latency.
- Retrain when approval policy, fraud patterns, or applicant mix changes materially.
