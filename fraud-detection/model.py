"""Card fraud detection: class weights, time-ordered split, threshold chosen by cost."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = ("https://raw.githubusercontent.com/nsethi31/"
       "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv")
DATA = Path(__file__).parent / "data" / "creditcard.csv"
BLOCK_COST = 5.0  # assumed cost of wrongly blocking a genuine customer


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        print("Downloading about 100 MB, first run only...")
        urlretrieve(URL, DATA)
    return pd.read_csv(DATA).sort_values("Time").reset_index(drop=True)


def cost(y, p, amount, threshold):
    """A missed fraud loses its amount; a false alarm costs BLOCK_COST."""
    flagged = p >= threshold
    missed = amount[(y == 1) & ~flagged].sum()
    return float(missed + BLOCK_COST * ((y == 0) & flagged).sum())


def best_threshold(y, p, amount):
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), [0.995, 0.999, 0.9999, 1.01]]))
    return float(min(grid, key=lambda t: cost(y, p, amount, t)))


def main():
    df = load()
    y = df["Class"].to_numpy()
    amount = df["Amount"].to_numpy()
    X = df.drop(columns=["Class", "Time"])
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)  # oldest 60% train, next 20% tune

    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    pipe.fit(X[:a], y[:a])
    p = pipe.predict_proba(X)[:, 1]
    chosen = best_threshold(y[a:b], p[a:b], amount[a:b])

    y_test, p_test, amt_test = y[b:], p[b:], amount[b:]
    print(f"Fraud share overall: {y.mean():.3%}   test frauds: {y_test.sum()}")
    print(f"PR-AUC: {average_precision_score(y_test, p_test):.3f}")
    print(f"{'threshold':>10} {'precision':>10} {'recall':>8} {'flagged':>8} {'cost':>10}")
    for label, t in [("default", 0.5), ("by cost", chosen)]:
        flag = p_test >= t
        print(f"{t:>10.4f} {precision_score(y_test, flag, zero_division=0):>10.1%}"
              f" {recall_score(y_test, flag):>8.1%} {flag.sum():>8}"
              f" {cost(y_test, p_test, amt_test, t):>10,.0f}  ({label})")
    print(f"Flag nothing: accuracy {1 - y_test.mean():.2%}, recall 0%, "
          f"cost {amt_test[y_test == 1].sum():,.0f}")


if __name__ == "__main__":
    main()
