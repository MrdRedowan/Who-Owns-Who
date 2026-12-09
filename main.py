"""Smartphone addiction screener: FastAPI serving the Phase 10 model."""
import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

import features  # needed to load the saved pipeline

ROOT = Path(__file__).parent
STATE = joblib.load(ROOT / "model" / "preprocess.joblib")
# XGBoost is stored in its own format, which is portable between Windows and Linux.
MODEL = XGBClassifier()
MODEL.load_model(ROOT / "model" / "xgboost.json")
VERSION = "1.0.0"
app = FastAPI(title="Who Owns Who?", version=VERSION)


class Answers(BaseModel):
    """The top 10 features (by SHAP). Limits match the training data."""
    daily_screen_time_hours: float = Field(ge=0.5, le=15)
    weekend_screen_time: float = Field(ge=0.5, le=18)
    social_media_hours: float = Field(ge=0, le=8)
    notifications_per_day: int = Field(ge=20, le=250)
    app_opens_per_day: int = Field(ge=15, le=180)
    work_study_hours: float = Field(ge=0, le=6)
    gaming_hours: float = Field(ge=0, le=4)
    sleep_hours: float = Field(ge=4.5, le=9)
    age: int = Field(ge=18, le=35)
    gender: Literal["Female", "Male", "Other"]


def to_row(answers: dict) -> pd.DataFrame:
    # The other 8 columns stay blank; the pipeline fills them in.
    columns = features.NUM_COLS + features.NOMINAL_COLS + features.ORDINAL_COLS
    row = pd.DataFrame([answers]).reindex(columns=columns)
    row[features.NUM_COLS] = row[features.NUM_COLS].astype("float32")
    text = features.ORDINAL_COLS + features.NOMINAL_COLS
    row[text] = row[text].astype(object)
    return row


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    commit = os.getenv("RENDER_GIT_COMMIT", "local")[:7]
    return {"status": "ok", "version": VERSION, "commit": commit}


@app.post("/predict")
def predict(answers: Answers):
    row = STATE["prep"].transform(to_row(answers.model_dump()))
    p = MODEL.predict_proba(row)[:, 1]
    if STATE["calibrator"] is not None:
        p = STATE["calibrator"].predict(p)
    probability = float(np.clip(p[0], 0, 1))
    threshold = float(STATE["threshold"])
    return {"addicted": probability >= threshold,
            "probability": probability, "threshold": threshold}
