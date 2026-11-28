# Deploy the API on Render (public URL)

Localhost (127.0.0.1) = only your laptop. A Render URL = anyone with the link.

## 0. Before you start (on your laptop)
    python train.py                 # creates model.joblib
    python make_requirements.py     # pins library versions + .python-version
    python -m uvicorn app:app --host 0.0.0.0 --port 8000
    python test_api.py              # must end with: 30 passed, 0 failed

Why make_requirements.py? The model file only loads safely with the SAME scikit-learn
version that trained it. The script writes exact versions so Render matches your laptop.

## 1. Project structure (what goes to GitHub)
    amazon-failure-api/
    ├── app.py
    ├── features.py
    ├── train.py
    ├── model.joblib          <- must be included, the API loads it at startup
    ├── requirements.txt
    ├── .python-version
    ├── .gitignore            <- keeps data/ and .venv out
    ├── render.yaml           <- optional
    └── test_api.py

## 2. Push to GitHub
    git init
    git add .
    git status                      # check: no data/ folder, model.joblib is listed
    git commit -m "Amazon order failure API"
    git branch -M main
    git remote add origin YOUR_GITHUB_REPOSITORY_URL
    git push -u origin main

## 3. Create the service on Render
1. Render > New > Web Service > connect the GitHub repository
2. Runtime: Python 3
3. Build Command:  pip install -r requirements.txt
4. Start Command:  uvicorn app:app --host 0.0.0.0 --port $PORT
5. Deploy, read the logs, copy the public URL

## 4. Test the public API
    python test_api.py https://YOUR-SERVICE.onrender.com
The first request can take about a minute on a free plan (the service sleeps when idle).
Also open  https://YOUR-SERVICE.onrender.com/docs  and try POST /predict.

## Troubleshooting
| Problem | Check |
|---|---|
| Build fails | package names and versions in requirements.txt, read the build log |
| App fails to start | app.py, features.py and model.joblib must be in the repo root |
| FileNotFoundError model.joblib | it was ignored or not committed: git add model.joblib |
| InconsistentVersionWarning | run make_requirements.py after train.py, commit, push |
| 422 on prediction | send all 7 fields exactly as in /docs |
| Local works, public does not | URL correct? Do not add /docs to the base URL |
