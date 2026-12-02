"""Central settings. Every threshold lives here so it is easy to tune and explain."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"

INTENTS_CSV = DATA_DIR / "intents.csv"
KNOWLEDGE_JSON = DATA_DIR / "knowledge.json"
CITIES_TXT = DATA_DIR / "cities.txt"

# Which retriever to use for knowledge questions: "tfidf" (default, no extra installs)
# or "embedding" (needs `pip install -r requirements-embeddings.txt`).
RETRIEVER = os.getenv("RETRIEVER", "tfidf").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Below this intent confidence we do not trust the classifier and fall back to retrieval.
MIN_INTENT_CONFIDENCE = float(os.getenv("MIN_INTENT_CONFIDENCE", "0.35"))

# Minimum similarity for a knowledge answer to be shown (scores differ per retriever).
MIN_RETRIEVAL_SCORE = {
    "tfidf": float(os.getenv("MIN_TFIDF_SCORE", "0.12")),
    "embedding": float(os.getenv("MIN_EMBEDDING_SCORE", "0.35")),
}

# When a place name exists in several countries, prefer this one (ISO code).
PREFERRED_COUNTRY = os.getenv("PREFERRED_COUNTRY", "IN").upper()

FORECAST_DAYS = 7          # Open-Meteo gives up to 16; 7 keeps answers short.
HTTP_TIMEOUT_SECONDS = 8
FORECAST_CACHE_SECONDS = 600  # reuse an API response for 10 minutes
