# Fintech projects

Three small projects to learn fintech by building.

## Setup

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

The datasets download on the first run and are not stored in this repo.

## 1. Credit risk model

    python credit-risk/model.py

Logistic regression on the German Credit data (1,000 applicants). Sex, foreign worker status and age are left out.

Result: AUC 0.795, KS 0.495, plus the main reasons for the riskiest applicant.

Limits: the data is small and old, has no dates (so the split is random), and these numbers come from a single split.

## 2. Fraud detection

    python fraud-detection/model.py

Card transactions (0.173% fraud). Trains on the oldest 60%, picks the threshold on the next 20%, tests on the newest 20%.

| Threshold | Precision | Recall | Flagged | Cost |
|---|---|---|---|---|
| 0.5 | 4.4% | 89.3% | 1520 | 9,606 |
| Chosen by cost (0.9999) | 75.0% | 72.0% | 72 | 2,978 |
| Flag nothing | - | 0% | 0 | 7,729 |

At the default threshold the model costs more than doing nothing. Cost assumes a missed fraud loses its amount and a false alarm costs 5.

Limits: only 75 frauds in the test set; class-weighted scores are not real probabilities; most features are anonymised.

## 3. Payments ledger

    cd payments-ledger
    docker compose up -d
    uvicorn app:app --reload       # API docs at http://localhost:8000/docs

Double-entry transfers in integer paise. Each transfer needs an `Idempotency-Key` header, so retries charge once.
Fund an account by transferring from `bank`.

Tests (they empty the tables, so use only a throwaway database):

    python -m pytest

This is a learning project with no authentication. Do not expose it to the internet.
