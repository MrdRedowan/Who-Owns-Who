"""Shared feature definitions and preprocessing pipelines (Smartphone Addiction project)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline   # lets Phase 4 add SMOTE etc. as a pipeline step

TARGET = "addicted_label"
TIME5 = ["daily_screen_time_hours", "weekend_screen_time", "social_media_hours",
         "work_study_hours", "gaming_hours"]
OTHER_NUM = ["age", "sleep_hours", "notifications_per_day", "app_opens_per_day",
             "phone_free_time_per_day", "failed_usage_reduction_attempts"]
NUM_COLS = TIME5 + OTHER_NUM
NOMINAL_COLS = ["gender", "academic_work_impact"]
ORDINAL_ORDER = {
    "stress_level": ["Low", "Medium", "High"],
    "phone_usage_during_meals": ["Never", "Rarely", "Sometimes", "Often", "Always"],
    "nomophobia_level": ["Very Low", "Low", "Moderate", "High", "Very High"],
    "phone_usage_during_conversations": ["Never", "Rarely", "Sometimes", "Often", "Always"],
    "phantom_notification_experience": ["Never", "Rarely", "Sometimes", "Often", "Very Often"]}
ORDINAL_COLS = list(ORDINAL_ORDER)
ENGINEERED = ["weekend_minus_daily", "social_share", "gaming_share", "work_share", "screen_avg", "active_hours"]

# Three feature sets: A = all original columns, B = the 5 time features, C = time features + engineered ones
FEATURE_SETS = {
    "A": dict(num=NUM_COLS, nom=NOMINAL_COLS, ord=ORDINAL_COLS),
    "B": dict(num=TIME5, nom=[], ord=[]),
    "C": dict(num=TIME5 + ENGINEERED, nom=[], ord=[]),
}


class TimeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds the 6 row-wise features. Learns nothing from the data, so it cannot leak.
    A blank ingredient gives a blank result (filled later by the pipeline's imputer)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = X["daily_screen_time_hours"]
        w = X["weekend_screen_time"]
        s, g, k = X["social_media_hours"], X["gaming_hours"], X["work_study_hours"]
        d_safe = d.where(d > 0)                      # avoid dividing by zero
        X["weekend_minus_daily"] = w - d
        X["social_share"] = s / d_safe
        X["gaming_share"] = g / d_safe
        X["work_share"] = k / d_safe
        X["screen_avg"] = (5 * d + 2 * w) / 7
        X["active_hours"] = s + g + k
        return X


def make_preprocessor(feature_set="C", scale=True, indicators=True):
    """Median imputation (+ missing flags) and scaling for numbers, one-hot for nominal text,
    ordered codes for ordinal text. Always used INSIDE a pipeline, so it is fitted on training folds only."""
    spec, parts = FEATURE_SETS[feature_set], []
    if spec["num"]:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=indicators))]
        if scale:
            steps.append(("scale", StandardScaler()))
        parts.append(("num", SkPipeline(steps), spec["num"]))
    if spec["nom"]:
        parts.append(("nominal", SkPipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), spec["nom"]))
    if spec["ord"]:
        cats = [ORDINAL_ORDER[c] for c in spec["ord"]]
        steps = [("encode", OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value",
                                           unknown_value=np.nan, encoded_missing_value=np.nan)),
                 ("impute", SimpleImputer(strategy="median", add_indicator=indicators))]
        if scale:
            steps.append(("scale", StandardScaler()))
        parts.append(("ordinal", SkPipeline(steps), spec["ord"]))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")


def build_pipeline(model, feature_set="C", sampler=None, scale=True, indicators=True):
    """raw columns -> engineered features -> preprocessing -> [optional sampler] -> model.
    indicators=False drops the 0/1 "was missing" flags (used for the SMOTE/ADASYN experiment)."""
    steps = [("engineer", TimeFeatureEngineer()), ("prep", make_preprocessor(feature_set, scale, indicators))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return ImbPipeline(steps)
