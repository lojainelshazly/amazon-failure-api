"""
Tests the running API with Python requests.

Local:     1) python -m uvicorn app:app --reload      (terminal 1)
           2) python test_api.py                       (terminal 2)
Deployed:  python test_api.py https://your-service.onrender.com
"""
import json
import sys

import requests

# Base URL: first argument, else local. Do NOT add /docs or /predict.
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 60 if "127.0.0.1" not in BASE else 10   # free hosting may need time to wake up
print("Testing:", BASE, "\n")

# A real held-out order saved by train.py (falls back to a hand-written one)
try:
    with open("example_request.json", encoding="utf-8") as fh:
        valid = json.load(fh)
except FileNotFoundError:
    valid = {"order_date": "2022-05-14", "fulfillment": "Merchant",
             "ship_service_level": "Standard", "category": "Kurta",
             "size": "M", "ship_state": "Maharashtra", "b2b": False}

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}  {detail}")


def post(body, path="/predict"):
    return requests.post(BASE + path, json=body, timeout=TIMEOUT)


# 1. Home endpoint
r = requests.get(BASE + "/", timeout=TIMEOUT)
check("GET / returns 200", r.status_code == 200, r.text)
check("GET / lists the required features", "required_features" in r.json())

# 2. Valid request
r = post(valid)
print("\nValid request ->", r.status_code, r.json(), "\n")
check("valid request returns 200", r.status_code == 200, r.text)
data = r.json()
check("probability is between 0 and 1", 0 <= data.get("failure_probability", -1) <= 1)
check("prediction is a readable label", data.get("prediction") in ("Failed", "Not failed"))
check("probabilities add up to 1", abs(sum(data.get("probabilities", {}).values()) - 1) < 0.001)

# 3. Missing features must be rejected (one missing, then several missing)
body = {k: v for k, v in valid.items() if k != "b2b"}
r = post(body)
check("missing b2b returns 422", r.status_code == 422, r.text)
check("error names the missing feature", r.json().get("missing_features") == ["b2b"], r.text)

r = post({"order_date": valid["order_date"]})
check("only order_date sent returns 422", r.status_code == 422)
check("error lists all 6 missing features", len(r.json().get("missing_features", [])) == 6, r.text)

r = post({})
check("empty body returns 422", r.status_code == 422)

# 4. Unexpected features must be rejected
r = post({**valid, "has_promo": True})
check("unexpected has_promo returns 422", r.status_code == 422, r.text)
check("error names the unexpected feature", r.json().get("unexpected_features") == ["has_promo"], r.text)

r = post({**valid, "color": "red", "weight": 3})
check("two unexpected features are both reported",
      sorted(r.json().get("unexpected_features", [])) == ["color", "weight"], r.text)

# 5. Wrong values must be rejected
check("unknown fulfillment returns 422", post({**valid, "fulfillment": "Fedex"}).status_code == 422)
check("bad date returns 422", post({**valid, "order_date": "not-a-date"}).status_code == 422)
check("b2b as text returns 422", post({**valid, "b2b": "maybe"}).status_code == 422)
check("unknown category (typo) returns 422", post({**valid, "category": "Kurtaa"}).status_code == 422)

# 5b. Wrong request BODY type (like Session 7: features="not-a-dictionary")
r = post("not-a-dictionary")
check("body as a string returns 422", r.status_code == 422, r.text)
print("   body as string ->", json.dumps(r.json())[:150])
check("body as a list returns 422", post([1, 2, 3]).status_code == 422)
check("body null returns 422", post(None).status_code == 422)
r = requests.post(BASE + "/predict", data="{not json", headers={"Content-Type": "application/json"}, timeout=TIMEOUT)
check("broken JSON returns 422", r.status_code == 422, r.text)
r = post({**valid, "order_date": 12345})
check("date as number returns 422", r.status_code == 422, r.text)

# 5c. Other status codes
check("unknown route returns 404", requests.get(BASE + "/nope", timeout=TIMEOUT).status_code == 404)
check("GET on /predict returns 405", requests.get(BASE + "/predict", timeout=TIMEOUT).status_code == 405)
r = requests.get(BASE + "/health", timeout=TIMEOUT)
check("GET /health returns 200 and model loaded", r.status_code == 200, r.text)
r = requests.get(BASE + "/options", timeout=TIMEOUT)
check("GET /options lists categories", r.status_code == 200 and len(r.json()) > 0, r.text)

# 6. Batch
r = post([valid, valid], "/predict/batch")
check("batch of 2 returns 2 predictions", r.status_code == 200 and len(r.json()) == 2, r.text)
r = post([valid, {k: v for k, v in valid.items() if k != "size"}], "/predict/batch")
check("batch with one bad row returns 422", r.status_code == 422)
check("error points to row 1", r.json().get("missing_features") == ["1.size"], r.text)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
