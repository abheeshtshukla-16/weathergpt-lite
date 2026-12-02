"""Step 4 (knowledge route): find the best passage in data/knowledge.json.

Two interchangeable retrievers share one interface, `search(query, k)`:
  * TfidfRetriever: classic information retrieval with cosine similarity on TF-IDF vectors.
  * EmbeddingRetriever: semantic search with sentence-transformers (all-MiniLM-L6-v2).
Each document is indexed as "title + example questions + passage text".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import light_stem, normalize

# "whether" is normalised to "weather" (common typo), so it must not be a stop word.
STOP_WORDS = ENGLISH_STOP_WORDS - {"whether"}


def retrieval_text(text: str) -> str:
    """normalise -> drop stop words -> light stemming"""
    return " ".join(light_stem(w) for w in normalize(text).split() if w not in STOP_WORDS)


def load_knowledge(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8"))


def doc_to_text(doc: dict) -> str:
    return " ".join([doc["title"], " ".join(doc.get("questions", [])), doc["text"]])


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, docs: list):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(preprocessor=retrieval_text,
                                          ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([doc_to_text(d) for d in docs])

    def search(self, query: str, k: int = 3) -> list:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        top = np.argsort(scores)[::-1][:k]
        return [(self.docs[i], float(scores[i])) for i in top]


class EmbeddingRetriever:
    name = "embedding"

    def __init__(self, docs: list, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.docs = docs
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode([doc_to_text(d) for d in docs], normalize_embeddings=True)

    def search(self, query: str, k: int = 3) -> list:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ q  # cosine similarity, because vectors are normalised
        top = np.argsort(scores)[::-1][:k]
        return [(self.docs[i], float(scores[i])) for i in top]


def build_retriever(kind: str, docs: list, model_name: str):
    if kind == "embedding":
        try:
            return EmbeddingRetriever(docs, model_name)
        except ImportError:
            print("[retriever] sentence-transformers not installed: falling back to TF-IDF")
    return TfidfRetriever(docs)
