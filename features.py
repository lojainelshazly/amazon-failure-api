"""
Shared cleaning + feature code.

BOTH train.py and app.py import this file, so the way we prepare data for
training and the way we prepare a new order at prediction time can never drift apart.
(This mismatch is called "training/serving skew" and is the #1 bug when deploying models.)
"""
import re

import pandas as pd

# ---------------------------------------------------------------------------
# IMPORTANT: has_promo leaks the answer.
# In the data, 98.4% of CANCELLED orders have no promotion id, while 99.9% of
# DELIVERED orders have one. The column is filled in AFTER the outcome, so it is
# not available when a new order arrives. Keep this False for a real API.
# Set it to True only to reproduce the notebook's original (too good) numbers.
# ---------------------------------------------------------------------------
USE_PROMO = False   # if you set this to True, also add `has_promo: bool` to Order in app.py

NUM_COLS = ["month", "day_of_week_num"] + (["has_promo"] if USE_PROMO else [])
CAT_COLS = ["fulfillment", "ship_service_level", "category", "size", "ship_state", "b2b"]

# What the CLIENT must send. month and day_of_week_num are derived from order_date.
INPUT_FIELDS = ["order_date", "fulfillment", "ship_service_level", "category",
                "size", "ship_state", "b2b"] + (["has_promo"] if USE_PROMO else [])

TARGET_NAMES = {0: "Not failed", 1: "Failed"}

# Same state fixes as the notebook's cleaning cell
STATE_MAP = {
    "AR": "ARUNACHAL PRADESH", "NL": "NAGALAND", "PB": "PUNJAB", "RJ": "RAJASTHAN",
    "RAJSHTHAN": "RAJASTHAN", "RAJSTHAN": "RAJASTHAN", "ORISSA": "ODISHA",
    "PONDICHERRY": "PUDUCHERRY", "NEW DELHI": "DELHI",
    "PUNJAB/MOHALI/ZIRAKPUR": "PUNJAB",
    "ANDAMAN & NICOBAR": "ANDAMAN & NICOBAR ISLANDS",
    "DADRA AND NAGAR": "DADRA AND NAGAR HAVELI",
}


def is_failed(status: str) -> int:
    """Same target definition as the notebook (Cancelled, Returned, Lost/Damaged)."""
    if status == "Cancelled":
        return 1
    if status.startswith("Pending"):
        return 0
    return int(any(k in status for k in ("Returned", "Returning", "Rejected", "Lost", "Damaged")))


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """
    raw columns: order_date, fulfillment, ship_service_level, category, size,
                 ship_state, b2b  (and has_promo if USE_PROMO)
    returns the model-ready frame with NUM_COLS + CAT_COLS.
    """
    X = pd.DataFrame(index=raw.index)

    d = pd.to_datetime(raw["order_date"])
    X["month"] = d.dt.month
    X["day_of_week_num"] = d.dt.dayofweek          # Monday = 0
    if USE_PROMO:
        X["has_promo"] = raw["has_promo"].astype(int)

    X["fulfillment"] = raw["fulfillment"].astype("string").str.strip().str.title()
    X["ship_service_level"] = raw["ship_service_level"].astype("string").str.strip().str.title()
    X["category"] = raw["category"].astype("string").str.strip().str.title()
    X["size"] = raw["size"].astype("string").str.strip().str.upper().replace({"FREE": "Free"})

    state = raw["ship_state"].astype("string").str.strip().str.upper().replace(STATE_MAP).str.title()
    X["ship_state"] = state.map(lambda s: s if pd.isna(s) else re.sub(r"\bAnd\b", "and", s))

    X["b2b"] = raw["b2b"].astype(bool).astype(str)

    # object dtype + np.nan keeps SimpleImputer happy (same trick as the notebook)
    X[CAT_COLS] = X[CAT_COLS].astype(object).where(X[CAT_COLS].notna(), float("nan"))
    return X[NUM_COLS + CAT_COLS]
