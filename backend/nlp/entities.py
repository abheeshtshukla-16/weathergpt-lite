"""Step 3: entity extraction, meaning the place and the date in the question.

PLACE is found with three rules, tried in order:
  1. Gazetteer: a list of well-known city names (data/cities.txt), matched directly.
  2. Preposition pattern: "in / at / near / for / of <words>", checked with the
     geocoding API (if the API knows the place, we accept it).
  3. Capitalised words that are not common English or weather words, also geocoded.

DATE is found with regular expressions and turned into day offsets from today
(0 = today, 1 = tomorrow, ...), which index straight into the 7-day forecast.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Callable, Optional

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .preprocess import normalize

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# Words that can never be (part of) a place name in our questions.
NOT_A_PLACE = set(ENGLISH_STOP_WORDS) | set(WEEKDAYS) | {
    "today", "tomorrow", "tonight", "now", "right", "currently", "moment", "week", "weekend",
    "day", "days", "morning", "evening", "afternoon", "night", "next", "coming", "upcoming",
    "weather", "forecast", "rain", "rainfall", "temperature", "wind", "humidity", "snow",
    "sunny", "cloudy", "hot", "cold", "warm", "storm", "thunderstorm", "umbrella", "showers",
    "chance", "chances", "probability", "please", "outside", "like", "speed", "max", "min",
    "maximum", "minimum", "weekly", "fishing", "work", "match", "high", "low", "degrees",
    "conditions", "update", "report", "live", "present", "expected", "likely", "will", "rained",
    "hi", "hello", "hey", "thanks", "okay", "ok", "yes", "no", "what", "how", "is", "it",
}

PLACE_PREPOSITIONS = ["in", "at", "near", "around", "for", "of", "to"]


def load_gazetteer(path: Path) -> list:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if line and not line.startswith("#"):
            names.append(line)
    # Longest first so that "new delhi" wins over "delhi".
    return sorted(set(names), key=len, reverse=True)


class EntityExtractor:
    def __init__(self, gazetteer_path: Path, geocode: Callable[[str], Optional[dict]]):
        self.gazetteer = load_gazetteer(gazetteer_path)
        self.geocode = geocode

    # ---------------- place ----------------
    def extract_place(self, text: str) -> Optional[dict]:
        norm = normalize(text)

        # Rule 1: gazetteer. If the word before the hit could be part of the name
        # ("navi mumbai", "north goa"), try the longer name first.
        for name in self.gazetteer:
            m = re.search(rf"(?:\b([a-z]+) )?\b{re.escape(name)}\b", norm)
            if m:
                prev = m.group(1)
                if prev and prev not in NOT_A_PLACE and prev not in PLACE_PREPOSITIONS:
                    longer = self.geocode(f"{prev} {name}")
                    if longer:
                        return {**longer, "matched": f"{prev} {name}", "method": "gazetteer (extended)"}
                place = self.geocode(name)
                if place:
                    return {**place, "matched": name, "method": "gazetteer"}

        # Rule 2: "in <place>" style candidates. Prefer the specific prepositions (in/at/near).
        tokens = norm.split()
        candidates = []
        for i, tok in enumerate(tokens):
            if tok in PLACE_PREPOSITIONS:
                words = []
                for w in tokens[i + 1:]:
                    if w in NOT_A_PLACE or w.isdigit():
                        break
                    words.append(w)
                if words:
                    candidates.append((PLACE_PREPOSITIONS.index(tok), words))
        for _, words in sorted(candidates, key=lambda c: c[0]):
            # try "navi mumbai city" -> "navi mumbai" -> "navi"
            for n in range(min(len(words), 3), 0, -1):
                candidate = " ".join(words[:n])
                place = self.geocode(candidate)
                if place:
                    return {**place, "matched": candidate, "method": "pattern+geocoding"}

        # Rule 3: capitalised words in the original text (not the first word of the sentence)
        tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", text)
        for i, tok in enumerate(tokens):
            if i > 0 and tok[0].isupper() and tok.lower() not in NOT_A_PLACE:
                place = self.geocode(tok.lower())
                if place:
                    return {**place, "matched": tok, "method": "capitalised+geocoding"}
        return None

    def looks_like_bare_place(self, text: str) -> Optional[dict]:
        """For follow-up replies such as just 'Pune' after the bot asked 'Which city?'."""
        norm = normalize(text)
        if not norm or len(norm.split()) > 4:
            return None
        found = self.extract_place(text)
        if found:
            return found
        if all(w not in NOT_A_PLACE for w in norm.split()):
            place = self.geocode(norm)
            if place:
                return {**place, "matched": norm, "method": "bare-reply+geocoding"}
        return None

    # ---------------- date ----------------
    @staticmethod
    def extract_date(text: str, today: Optional[dt.date] = None) -> Optional[dict]:
        """Returns {"label": str, "days": [offsets]} or None if no date was mentioned."""
        norm = normalize(text)
        today = today or dt.date.today()

        m = re.search(r"\bnext (\d+) days?\b", norm)
        if m:
            n = max(1, min(int(m.group(1)), 7))
            return {"label": f"next {n} days", "days": list(range(n))}
        if re.search(r"\bday after tomorrow\b", norm):
            return {"label": "day after tomorrow", "days": [2]}
        if re.search(r"\b(tomorrow)\b", norm):
            return {"label": "tomorrow", "days": [1]}
        if re.search(r"\b(today|tonight|this evening|this morning|this afternoon)\b", norm):
            return {"label": "today", "days": [0]}
        if re.search(r"\b(right now|now|currently|at the moment)\b", norm):
            return {"label": "now", "days": [0], "now": True}
        if re.search(r"\bweekend\b", norm):
            sat = (5 - today.weekday()) % 7
            return {"label": "this weekend", "days": [sat, min(sat + 1, 6)] if sat < 6 else [0]}
        if re.search(r"\b(this week|next week|week|weekly|7 day|seven day|coming days|upcoming)\b", norm):
            return {"label": "the next 7 days", "days": list(range(7))}
        for i, name in enumerate(WEEKDAYS):
            if re.search(rf"\b{name}\b", norm):
                offset = (i - today.weekday()) % 7
                return {"label": name.capitalize(), "days": [offset]}
        return None
