"""
FastAPI service: send an order, get the probability that it fails.

Run:   python -m uvicorn app:app --reload
Docs:  http://127.0.0.1:8000/docs   (interactive, auto-generated)
"""
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import features as F

ART: dict = {}   # the loaded model lives here (loaded ONCE at startup, not per request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ART.update(joblib.load("model.joblib"))
    if ART["sklearn_version"] != sklearn.__version__:
        print(f"WARNING: model trained with scikit-learn {ART['sklearn_version']}, "
              f"running {sklearn.__version__}. Retrain with python train.py.")
    # The API and the saved model must agree on the feature names (course checkpoint)
    if set(Order.model_fields) != set(ART["input_fields"]):
        raise RuntimeError("Order fields in app.py do not match the model's input_fields. "
                           "Retrain, or update the Order class.")
    yield
    ART.clear()


app = FastAPI(
    title="Amazon Order Failure API",
    description="Educational project: predicts the probability that an Amazon India order fails.",
    version="1.1.0",
    lifespan=lifespan,
)

# Lets a frontend (React, Figma-to-code, Framer...) on another port call this API.
# For production, replace "*" with your real site address.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- Input / output shapes (Pydantic validates automatically) ----------
class Order(BaseModel):
    # extra="forbid": a field the model does not use is REJECTED, not silently ignored
    model_config = ConfigDict(extra="forbid")

    # No defaults anywhere: every feature is REQUIRED, so a missing one is rejected
    order_date: date = Field(examples=["2022-05-14"])
    fulfillment: Literal["Amazon", "Merchant"]
    ship_service_level: Literal["Standard", "Expedited"]
    category: str = Field(examples=["Kurta"])
    size: str = Field(examples=["M"])
    ship_state: str = Field(examples=["Maharashtra"])
    b2b: bool


class Prediction(BaseModel):
    prediction: str
    failure_probability: float
    probabilities: dict[str, float]
    predicted_failed: bool
    threshold: float
    times_average_risk: float = Field(description="probability divided by the average failure rate")
    warnings: list[str] = []


# ---------- Friendly 422 errors: say exactly which features are missing or unexpected ----------
@app.exception_handler(RequestValidationError)
async def explain_validation_error(request: Request, exc: RequestValidationError):
    missing, unexpected, invalid = [], [], []
    for e in exc.errors():
        field = ".".join(str(p) for p in e["loc"][1:])        # drop the leading "body"
        if e["type"] == "missing":
            missing.append(field)
        elif e["type"] == "extra_forbidden":
            unexpected.append(field)
        else:
            invalid.append({"field": field, "problem": e["msg"]})
    return JSONResponse(status_code=422, content={
        "message": "Input features do not match the model requirements",
        "required_features": ART.get("input_fields", F.INPUT_FIELDS),
        "missing_features": missing,
        "unexpected_features": unexpected,
        "invalid_values": invalid,
    })


# ---------- Core logic ----------
def score(orders: list[Order]) -> list[Prediction]:
    raw = pd.DataFrame([o.model_dump() for o in orders])
    X = F.prepare(raw)[ART["feature_names"]]    # same columns, same order as training

    # Friendly errors instead of silently accepting a typo like "Kurtaa"
    for col in ("category", "size", "ship_state"):
        bad = sorted(set(X[col].dropna()) - set(ART["choices"][col]))
        if bad:
            raise HTTPException(422, detail={
                "message": "Input features do not match the model requirements",
                "invalid_values": [{"field": col, "problem": f"Unknown value: {bad}",
                                    "allowed": ART["choices"][col]}],
            })

    names = ART["target_names"]
    proba = ART["pipeline"].predict_proba(X)[:, 1]
    lo, hi = ART["date_range"]
    results = []
    for o, p in zip(orders, proba):
        warn = []
        if not (lo <= str(o.order_date) <= hi):
            warn.append(f"Date is outside the training period ({lo} to {hi}); "
                        "month and weekday effects are unreliable.")
        failed = bool(p >= ART["threshold"])
        results.append(Prediction(
            prediction=names[int(failed)],
            failure_probability=round(float(p), 4),
            probabilities={names[0]: round(1 - float(p), 4), names[1]: round(float(p), 4)},
            predicted_failed=failed,
            threshold=ART["threshold"],
            times_average_risk=round(float(p) / ART["base_rate"], 2),
            warnings=warn,
        ))
    return results


# ---------- Endpoints ----------
@app.get("/")
def home():
    return {
        "message": "Order failure prediction API is running",
        "docs": "/docs",
        "prediction_endpoint": "/predict",
        "required_features": ART["input_fields"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "metrics": ART["metrics"], "trained_on": ART["date_range"],
            "uses_promo_feature": ART["use_promo"]}


@app.get("/options")
def options():
    """Valid values for each dropdown in a frontend form."""
    return ART["choices"]


@app.post("/predict", response_model=Prediction)
def predict(order: Order):
    return score([order])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(orders: list[Order]):
    if not 0 < len(orders) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 orders.")
    return score(orders)
