# Amazon Order Failure API

## Setup (Windows PowerShell, inside this folder)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## 1. Put your CSV here
    data/Amazon Sale Report.csv

## 2. Train (creates model.joblib)
    python train.py

## 3. Start the API
    uvicorn app:app --reload

Open http://127.0.0.1:8000/docs  -> try POST /predict from the browser.

## Example request body
    {
      "order_date": "2022-05-14",
      "fulfillment": "Merchant",
      "ship_service_level": "Standard",
      "category": "Kurta",
      "size": "M",
      "ship_state": "Maharashtra",
      "b2b": false
    }

## 4. Test it with Python requests (second terminal, API still running)
    python -m pip install -r requirements-dev.txt
    python test_api.py
Expected last line: 30 passed, 0 failed

Test a deployed API (same file, just give the URL):
    python test_api.py https://YOUR-SERVICE.onrender.com

## 5. Deploy
See DEPLOY.md (GitHub + Render, step by step).

## Files
- features.py : cleaning + features, shared by training and the API (prevents skew)
- train.py    : trains, picks the threshold on TRAIN only, saves model.joblib
- app.py      : FastAPI service (/, /health, /options, /predict, /predict/batch). Every feature is required, unexpected fields are rejected.
- test_api.py : 30 checks with requests (valid, missing, unexpected, wrong values, wrong body type, 404/405, batch). Works on localhost or a public URL
- make_requirements.py : pins library versions to match the machine that trained the model
- requirements-dev.txt : extra packages for testing only
- DEPLOY.md, render.yaml, .gitignore : deployment
- example_request.json : a real held-out order made by train.py

Always train and serve with the SAME scikit-learn version (retrain after upgrading).
