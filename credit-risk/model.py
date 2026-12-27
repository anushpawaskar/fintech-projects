"""Loan default model on the German Credit data, with a reason for every decision."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
DATA = Path(__file__).parent / "data" / "GermanCredit.csv"
# A lender should not decide on these, so the model never sees them.
EXCLUDED = ["personal_status_sex", "foreign_worker", "age"]


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    # In this file credit_risk is 1 = good, 0 = bad. We predict default (bad).
    y = (df.pop("credit_risk") == 0).astype(int)
    return df.drop(columns=EXCLUDED), y


def build(X):
    numbers = X.select_dtypes("number").columns.tolist()
    categories = [c for c in X.columns if c not in numbers]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numbers),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categories),
    ], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", LogisticRegression(C=0.5, max_iter=2000))])


def ks_statistic(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def explain(pipe, X_train, row, top=5):
    """Log-odds each input adds compared with the average training applicant."""
    prep, model = pipe["prep"], pipe["model"]
    delta = prep.transform(row)[0] - prep.transform(X_train).mean(axis=0)
    parts = dict.fromkeys(X_train.columns, 0.0)
    for name, value in zip(prep.get_feature_names_out(), delta * model.coef_[0]):
        rest = name.split("__", 1)[1]
        column = max((c for c in parts if rest == c or rest.startswith(c + "_")), key=len)
        parts[column] += float(value)
    ranked = sorted(parts.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return [(name, row.iloc[0][name], effect) for name, effect in ranked[:top]]


def main():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    pipe = build(X_train).fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    print(f"Test applicants: {len(y_test)}   default rate: {y_test.mean():.1%}")
    print(f"AUC: {roc_auc_score(y_test, p):.3f}   KS: {ks_statistic(y_test, p):.3f}")

    i = int(np.argmax(p))
    print(f"\nRiskiest test applicant: {p[i]:.1%} chance of default. Main reasons:")
    for name, value, effect in explain(pipe, X_train, X_test.iloc[[i]]):
        direction = "raises" if effect > 0 else "lowers"
        print(f"  {name} = {value}: {direction} risk ({effect:+.2f} log-odds)")


if __name__ == "__main__":
    main()
