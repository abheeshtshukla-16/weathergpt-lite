"""Step 1 of the NLP pipeline: text normalisation.

Kept deliberately simple (no NLTK downloads): lowercase, expand contractions,
fix a few common spellings, strip punctuation. Both the intent classifier and
the retriever use this function, so they see text in the same form.
"""
import re

CONTRACTIONS = {
    "what's": "what is",
    "how's": "how is",
    "it's": "it is",
    "where's": "where is",
    "won't": "will not",
    "can't": "can not",
    "don't": "do not",
    "isn't": "is not",
    "i'm": "i am",
    "tomorrow's": "tomorrow",
    "today's": "today",
}

SPELLING = {
    "tmrw": "tomorrow",
    "tmr": "tomorrow",
    "2moro": "tomorrow",
    "tomorow": "tomorrow",
    "temp": "temperature",
    "wthr": "weather",
    "whether": "weather",
    "raining": "rain",
    "rainy": "rain",
    "rains": "rain",
    "windy": "wind",
    "winds": "wind",
    "u": "you",
    "pls": "please",
}

_PUNCT = re.compile(r"[^a-z0-9%\s]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    text = _PUNCT.sub(" ", text)
    words = [SPELLING.get(w, w) for w in text.split()]
    return _SPACES.sub(" ", " ".join(words)).strip()


def tokenize(text: str) -> list:
    return normalize(text).split()


def light_stem(word: str) -> str:
    """Tiny suffix stripper so that flooding/floods/flooded -> flood, cyclones -> cyclone.
    Used only for retrieval (never for place names). It is applied to both the
    documents and the query, so it only needs to be consistent, not linguistically perfect."""
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word
