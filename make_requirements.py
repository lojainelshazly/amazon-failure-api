"""
Writes requirements.txt (pinned) and .python-version from the environment that
TRAINED model.joblib, so the server loads the model with the same library versions.

Run once after train.py:   python make_requirements.py
"""
import sys
from importlib.metadata import version

import joblib

art = joblib.load("model.joblib")
trained_with = art["sklearn_version"]
installed = version("scikit-learn")
if trained_with != installed:
    raise SystemExit(f"model.joblib was trained with scikit-learn {trained_with} "
                     f"but {installed} is installed here. Run python train.py again first.")

pkgs = ["pandas", "numpy", "scikit-learn", "joblib", "fastapi", "uvicorn", "pydantic"]
with open("requirements.txt", "w", encoding="utf-8") as fh:
    for p in pkgs:
        fh.write(f"{p}=={version(p)}\n")
with open(".python-version", "w", encoding="utf-8") as fh:
    fh.write(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}\n")

print(open("requirements.txt").read())
print("Python", open(".python-version").read().strip(), "-> saved to .python-version")
