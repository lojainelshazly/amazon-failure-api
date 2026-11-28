"""
Train the order-failure model and save EVERYTHING the API needs in one file: model.joblib

Run:   python train.py --csv "data/Amazon Sale Report.csv"
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import features as F

# No class_weight on purpose: "balanced" inflates the probabilities (a 13% risk would show
# as ~44%), which misleads anyone reading the number. The THRESHOLD handles the imbalance.
# If you paste your notebook's `rf_random.best_params_` here and it contains class_weight,
# treat the output as a "risk score", not a true probability.
RF_PARAMS = dict(n_estimators=200, max_depth=12, min_samples_leaf=20)


def load_data(csv_path: str):
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.drop(columns=["index"], errors="ignore").drop_duplicates()   # same as notebook

    raw = pd.DataFrame({
        "order_date": pd.to_datetime(df["Date"], format="%m-%d-%y"),
        "fulfillment": df["Fulfilment"],
        "ship_service_level": df["ship-service-level"],
        "category": df["Category"],
        "size": df["Size"],
        "ship_state": df["ship-state"],
        "b2b": df["B2B"],
        "has_promo": df["promotion-ids"].notna(),
    })
    y = df["Status"].astype(str).map(F.is_failed)
    return F.prepare(raw), y, raw


def main(csv_path: str, out_path: str):
    X, y, raw = load_data(csv_path)
    dates = raw["order_date"]
    print(f"Rows: {len(X):,} | failure rate: {y.mean():.2%} | use promo feature: {F.USE_PROMO}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", num_pipe, F.NUM_COLS), ("cat", cat_pipe, F.CAT_COLS)])
    pipe = Pipeline([("prep", prep),
                     ("model", RandomForestClassifier(**RF_PARAMS, random_state=42, n_jobs=-1))])

    # Choose the threshold on TRAIN ONLY (cross-validated), so the test set stays untouched.
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    p_cv = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y_train, (p_cv >= t).astype(int), zero_division=0) for t in grid]
    threshold = float(grid[int(np.argmax(f1s))])

    pipe.fit(X_train, y_train)
    p_test = pipe.predict_proba(X_test)[:, 1]
    pred = (p_test >= threshold).astype(int)
    metrics = {
        "threshold": round(threshold, 2),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, p_test), 4),
        "f1_if_we_flag_every_order": round(f1_score(y_test, np.ones_like(y_test)), 4),
    }
    print("Honest test-set results:", metrics)

    choices = {c: sorted(X[c].dropna().unique().tolist())
               for c in ["fulfillment", "ship_service_level", "category", "size", "ship_state"]}

    # A real, held-out order to paste into /docs or to use in tests (same idea as the course notebook)
    ok = X_test.dropna()
    i = ok.index[0]
    example = {
        "order_date": str(raw.loc[i, "order_date"].date()),
        "fulfillment": ok.loc[i, "fulfillment"],
        "ship_service_level": ok.loc[i, "ship_service_level"],
        "category": ok.loc[i, "category"],
        "size": ok.loc[i, "size"],
        "ship_state": ok.loc[i, "ship_state"],
        "b2b": ok.loc[i, "b2b"] == "True",
    }
    with open("example_request.json", "w", encoding="utf-8") as fh:
        json.dump(example, fh, indent=2)
    print("Example request saved to example_request.json:", example,
          "| real outcome:", F.TARGET_NAMES[int(y.loc[i])])

    joblib.dump({
        "pipeline": pipe,
        "feature_names": F.NUM_COLS + F.CAT_COLS,   # the exact columns the model expects, in order
        "input_fields": F.INPUT_FIELDS,             # the fields a client must send
        "target_names": F.TARGET_NAMES,
        "threshold": threshold,
        "base_rate": float(y.mean()),
        "choices": choices,
        "date_range": [str(dates.min().date()), str(dates.max().date())],
        "metrics": metrics,
        "use_promo": F.USE_PROMO,
        "sklearn_version": sklearn.__version__,
    }, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/Amazon Sale Report.csv")
    ap.add_argument("--out", default="model.joblib")
    a = ap.parse_args()
    main(a.csv, a.out)
