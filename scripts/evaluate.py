"""Offline evaluation for the project report. No internet needed.

    python -m scripts.evaluate

Reports:
  1. Intent classifier: 5-fold cross-validation on the training data, plus accuracy on
     the held-out test set (data/test_questions.csv), per-intent scores and misclassifications.
  2. Knowledge retrieval: Top-1 accuracy, Top-3 accuracy and MRR on the knowledge questions
     of the test set, for TF-IDF (and embeddings too, if sentence-transformers is installed).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import classification_report  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

from backend import config  # noqa: E402
from backend.nlp.intent import IntentClassifier, build_pipeline, load_intent_data  # noqa: E402
from backend.nlp.retriever import EmbeddingRetriever, TfidfRetriever, load_knowledge  # noqa: E402


def load_test():
    with open(config.DATA_DIR / "test_questions.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eval_intents(test):
    print("=" * 60, "\nINTENT CLASSIFICATION\n" + "=" * 60)
    texts, labels = load_intent_data(config.INTENTS_CSV)
    cv = cross_val_score(build_pipeline(), texts, labels, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
    print(f"Training examples: {len(texts)}  |  5-fold CV accuracy: {cv.mean():.3f} ± {cv.std():.3f}")

    clf = IntentClassifier(config.INTENTS_CSV)
    y_true = [r["intent"] for r in test]
    y_pred = [clf.predict(r["question"])["intent"] for r in test]
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(test)
    print(f"Held-out test questions: {len(test)}  |  accuracy: {acc:.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))
    wrong = [(r["question"], t, p) for r, t, p in zip(test, y_true, y_pred) if t != p]
    if wrong:
        print("Misclassified:")
        for q, t, p in wrong:
            print(f"  - {q!r}: expected {t}, got {p}")


def eval_retriever(retriever, rows):
    top1 = top3 = mrr = 0.0
    misses = []
    for r in rows:
        ids = [d["id"] for d, _ in retriever.search(r["question"], k=len(retriever.docs))]
        rank = ids.index(r["expected_doc"]) + 1
        top1 += rank == 1
        top3 += rank <= 3
        mrr += 1 / rank
        if rank != 1:
            misses.append((r["question"], r["expected_doc"], ids[0], rank))
    n = len(rows)
    print(f"{retriever.name:>10}:  Top-1 {top1 / n:.3f}   Top-3 {top3 / n:.3f}   MRR {mrr / n:.3f}")
    for q, exp, got, rank in misses:
        print(f"{'':12}miss: {q!r} expected {exp} (rank {rank}), top was {got}")


def eval_retrieval(test):
    print("\n" + "=" * 60, "\nKNOWLEDGE RETRIEVAL\n" + "=" * 60)
    docs = load_knowledge(config.KNOWLEDGE_JSON)
    rows = [r for r in test if r["expected_doc"]]
    print(f"Documents: {len(docs)}  |  knowledge test questions: {len(rows)}")
    eval_retriever(TfidfRetriever(docs), rows)
    try:
        eval_retriever(EmbeddingRetriever(docs, config.EMBEDDING_MODEL), rows)
    except ImportError:
        print(" embedding:  skipped (pip install -r requirements-embeddings.txt to compare)")


if __name__ == "__main__":
    test_rows = load_test()
    eval_intents(test_rows)
    eval_retrieval(test_rows)
