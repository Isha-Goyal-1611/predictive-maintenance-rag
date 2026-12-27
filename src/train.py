from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import build_processor

def build_baseline(class_weight=None):
    return Pipeline([
        ("preprocess", build_processor()),
        ("model", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42))
    ])
