"""Step 2: intent classification with TF-IDF features and Logistic Regression.

Two kinds of TF-IDF features are combined:
  * word n-grams (1-2): capture phrases such as "will it rain", "orange alert"
  * character n-grams (2-4): tolerate typos such as "forcast", "temprature"
The model trains in well under a second, so we retrain it every time the app starts
instead of shipping a saved model file.
"""
from __future__ import annotations

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .preprocess import normalize


def load_intent_data(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["intent"] for r in rows]


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb",
                                 ngram_range=(2, 4), sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(max_iter=2000, C=10)),
    ])


class IntentClassifier:
    def __init__(self, data_path: Path):
        texts, labels = load_intent_data(data_path)
        self.pipeline = build_pipeline()
        self.pipeline.fit(texts, labels)
        self.labels = list(self.pipeline.classes_)

    def predict(self, text: str) -> dict:
        probs = self.pipeline.predict_proba([text])[0]
        ranked = sorted(zip(self.labels, probs), key=lambda p: p[1], reverse=True)
        return {
            "intent": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 3),
            "top3": [{"intent": i, "p": round(float(p), 3)} for i, p in ranked[:3]],
        }
