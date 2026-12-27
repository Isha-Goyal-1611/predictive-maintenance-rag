from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.features import build_processor

def build_baseline(class_weight=None):
    return Pipeline([
        ("preprocess", build_processor()),
        ("model", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42))
    ])

def build_random_forest(class_weight=None):
    return Pipeline([
        ("preprocess", build_processor()),
        ("model", RandomForestClassifier(n_estimators=300,class_weight=class_weight,random_state=42, n_jobs=-1)),
    ])

def build_xgboost():
    return Pipeline([
        ("preprocess", build_processor()),
        ("model",XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=42)),
    ])