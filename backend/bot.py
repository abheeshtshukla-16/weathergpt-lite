"""The router: the "hybrid" part of WeatherGPT Lite.

    question
       │
       ▼
  preprocess ─► intent classifier ─┬─ greeting / help ─────────► canned reply
                                   ├─ live intent ─► entities ─► Open-Meteo ─► templates
                                   └─ knowledge / unsure ──────► retriever ─► passage

Every reply also carries a `trace` dict, which shows each step's decision. The
frontend shows it under "How I answered", which is useful in a demo or viva.
"""
from __future__ import annotations

from . import config
from .nlp.entities import EntityExtractor
from .nlp.intent import IntentClassifier
from .nlp.preprocess import normalize
from .nlp.retriever import build_retriever, load_knowledge
from .responder import answer_live, place_label
from .services import weather

LIVE_INTENTS = {"weather_now", "forecast", "rain", "temperature", "wind"}

HELP_TEXT = (
    "I answer two kinds of questions:\n"
    "• Live weather for any city: \"Will it rain in Pune tomorrow?\", \"Temperature in Delhi\", "
    "\"Forecast for Chennai this weekend\", \"How windy is it in Puri?\"\n"
    "• Weather knowledge and safety: \"What does an orange alert mean?\", \"What is a cyclone?\", "
    "\"What should I do during a heatwave?\", \"How do I read satellite images?\""
)

EXAMPLES = ["Will it rain in Mumbai tomorrow?", "What does an orange alert mean?",
            "Forecast for Delhi this week", "What to do during a cyclone?"]


class WeatherBot:
    def __init__(self):
        self.intents = IntentClassifier(config.INTENTS_CSV)
        self.docs = load_knowledge(config.KNOWLEDGE_JSON)
        self.retriever = build_retriever(config.RETRIEVER, self.docs, config.EMBEDDING_MODEL)
        self.entities = EntityExtractor(config.CITIES_TXT, weather.geocode)

    # ------------------------------------------------------------------
    def reply(self, message: str, context: dict = None) -> dict:
        context = dict(context or {})
        trace = {"input": message, "normalized": normalize(message)}
        try:
            return self._reply(message.strip(), context, trace)
        except weather.WeatherServiceError as e:
            trace["error"] = str(e)
            return self._out("Sorry, I couldn't reach the weather service just now. Please try again in a moment.",
                             trace, context)

    def _reply(self, message: str, context: dict, trace: dict) -> dict:
        if not message:
            return self._out("Ask me something about the weather!", trace, context, followups=EXAMPLES)

        # 1. Follow-up: last turn we asked "which city?"; this message may just be a place name.
        pending = context.pop("pending", None)
        if pending:
            place = self.entities.looks_like_bare_place(message)
            if place:
                trace["route"] = "live (follow-up answer to 'which city?')"
                trace["intent"] = {"intent": pending["intent"], "confidence": None, "top3": []}
                return self._live(pending["intent"], place, pending.get("date"), trace, context)

        # 2. Intent classification
        pred = self.intents.predict(message)
        trace["intent"] = pred
        intent = pred["intent"]

        # 3. Elliptical follow-up: "what about the weekend?" / "and Delhi?" after a live answer.
        #    Short message, classifier not confident it is a live question by itself, but it
        #    contains a date or a place, so reuse the previous live intent and fill in the gaps.
        followup = self._elliptical_followup(message, pred, context, trace)
        if followup:
            return followup

        if pred["confidence"] < config.MIN_INTENT_CONFIDENCE:
            trace["route"] = f"knowledge (intent confidence below {config.MIN_INTENT_CONFIDENCE})"
            return self._knowledge(message, trace, context)

        if intent == "greeting":
            trace["route"] = "small talk"
            norm = trace["normalized"]
            if "thank" in norm:
                text = "You're welcome! Stay safe. 🌦️"
            elif "bye" in norm:
                text = "Goodbye! Stay weather-aware. 👋"
            else:
                text = "Hello! I'm WeatherGPT Lite. Ask me about live weather in any city, or about alerts and safety."
            return self._out(text, trace, context, followups=EXAMPLES)

        if intent == "help":
            trace["route"] = "help"
            return self._out(HELP_TEXT, trace, context, followups=EXAMPLES)

        if intent in LIVE_INTENTS:
            date = self.entities.extract_date(message)
            place = self.entities.extract_place(message)
            if not place and context.get("place"):
                place = {**context["place"], "method": "remembered from earlier in the chat"}
            if not place:
                trace["route"] = "live: waiting for a city"
                context["pending"] = {"intent": intent, "date": date}
                return self._out("Which city or town should I check?", trace, context)
            trace["route"] = "live weather (Open-Meteo)"
            return self._live(intent, place, date, trace, context)

        trace["route"] = "knowledge retrieval"
        return self._knowledge(message, trace, context)

    # ------------------------------------------------------------------
    def _elliptical_followup(self, message: str, pred: dict, context: dict, trace: dict):
        last = context.get("last_intent")
        confident_live = pred["intent"] in LIVE_INTENTS and pred["confidence"] >= config.MIN_INTENT_CONFIDENCE
        small_talk = pred["intent"] in ("greeting", "help") and pred["confidence"] >= config.MIN_INTENT_CONFIDENCE
        if not last or confident_live or small_talk or len(trace["normalized"].split()) > 5:
            return None
        date = self.entities.extract_date(message)
        place = self.entities.extract_place(message) or (None if date else self.entities.looks_like_bare_place(message))
        if not date and not place:
            return None
        if not place:
            if not context.get("place"):
                return None
            place = {**context["place"], "method": "remembered from earlier in the chat"}
        trace["route"] = f"live (follow-up: reusing previous intent '{last}')"
        return self._live(last, place, date or context.get("last_date"), trace, context)

    def _live(self, intent: str, place: dict, date, trace: dict, context: dict) -> dict:
        trace["entities"] = {
            "place": place_label(place),
            "place_method": place.get("method"),
            "coordinates": [round(place["lat"], 3), round(place["lon"], 3)],
            "date": date["label"] if date else "(none: default used)",
        }
        fc = weather.get_forecast(place["lat"], place["lon"])
        out = answer_live(intent, place, fc, date)
        context["place"] = {k: place[k] for k in ("name", "region", "country", "lat", "lon")}
        context["last_intent"] = intent
        context["last_date"] = date
        return self._out(out["answer"], trace, context, source=out["source"], followups=out["followups"])

    def _knowledge(self, message: str, trace: dict, context: dict) -> dict:
        results = self.retriever.search(message, k=3)
        threshold = config.MIN_RETRIEVAL_SCORE[self.retriever.name]
        trace["retrieval"] = {
            "method": self.retriever.name,
            "threshold": threshold,
            "top3": [{"id": d["id"], "title": d["title"], "score": round(s, 3)} for d, s in results],
        }
        best, score = results[0]
        if score < threshold:
            trace["route"] += " → no confident match"
            return self._out("I'm not sure about that one. I can tell you live weather for a city, or explain "
                             "weather alerts, cyclones, heatwaves, floods, monsoon and safety tips.",
                             trace, context, followups=EXAMPLES)
        related = [d["questions"][0].capitalize() + "?" for d, s in results[1:] if s >= threshold]
        return self._out(best["text"], trace, context, title=best["title"],
                         source=best["source"], followups=related)

    @staticmethod
    def _out(answer: str, trace: dict, context: dict, title: str = None,
             source: str = None, followups: list = None) -> dict:
        return {"answer": answer, "title": title, "source": source,
                "followups": followups or [], "context": context, "trace": trace}
