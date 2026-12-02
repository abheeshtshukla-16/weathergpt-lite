# WeatherGPT Lite: Architecture & Design Decisions

## 1. Problem

Weather information is scattered across portals, bulletins and satellite products. Citizens and
disaster managers need **quick, plain-language answers** to natural-language questions, such as:

- *"Will it rain in Pune tomorrow?"* → needs **live data**
- *"What does an orange alert mean?"* → needs **domain knowledge**

These two kinds of question need different machinery, so the system is a **hybrid**: a classifier
routes each question to either a *live-data pipeline* or a *retrieval pipeline*.

## 2. Architecture

```
                         ┌──────────────────────────── Frontend (HTML/CSS/JS) ───────────────────────────┐
                         │  chat UI · suggestion chips · "How I answered" pipeline trace                  │
                         └───────────────────────────────┬───────────────────────────────────────────────┘
                                                         │ POST /api/chat {message, context}
                                                         ▼
┌─────────────────────────────────────────────── Backend (FastAPI) ────────────────────────────────────────────┐
│                                                                                                              │
│   ① Preprocess          lowercase · expand contractions · fix common typos · strip punctuation               │
│          │                                                                                                   │
│          ▼                                                                                                   │
│   ② Intent classifier   TF-IDF (word 1-2 grams + char 2-4 grams) → Logistic Regression → 8 intents           │
│          │                                                                                                   │
│          ├── greeting / help ─────────────────────────────────────────────────► canned reply                 │
│          │                                                                                                   │
│          ├── LIVE (weather_now, forecast, rain, temperature, wind)                                           │
│          │      ③ Entity extraction: place (gazetteer → "in <X>" pattern → capitalised word, checked by      │
│          │                           geocoding)  ·  date (regex → day offsets 0..6)                          │
│          │      ④ Open-Meteo API: geocoding + 7-day forecast (free, no key)                                  │
│          │      ⑤ Template responder: plain language + IMD categories + safety advisories ──► answer         │
│          │                                                                                                   │
│          └── KNOWLEDGE (or low confidence)                                                                   │
│                 ③ Retriever: TF-IDF + light stemming (default) or sentence embeddings (optional)             │
│                    over 30 curated passages from public IMD / NDMA guidance                                  │
│                 ④ Best passage if score ≥ threshold, else a polite "not sure" ──────────────────► answer     │
│                                                                                                              │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Example walk-through: "Will it rain in Pune tomorrow?" (illustrative weather numbers)

| Step | Output |
|---|---|
| Preprocess | `will it rain in pune tomorrow` |
| Intent | `rain` (93%) → live route |
| Entities | place = Pune, Maharashtra (gazetteer, lat 18.52 / lon 73.86) · date = tomorrow → offset `[1]` |
| API | Open-Meteo daily forecast → `precipitation_probability_max[1]`, `precipitation_sum[1]` |
| Responder | "Tomorrow in Pune, Maharashtra: rain is likely (72% chance). About 12.0 mm expected, which is light rain by IMD categories. Carry an umbrella." |

### Code map

| File | Responsibility |
|---|---|
| `backend/nlp/preprocess.py` | Text normalisation; light stemming for retrieval |
| `backend/nlp/intent.py` | Intent classifier (train + predict) |
| `backend/nlp/entities.py` | Place and date extraction |
| `backend/nlp/retriever.py` | TF-IDF and embedding retrievers (same interface) |
| `backend/services/weather.py` | Open-Meteo geocoding + forecast, with caching |
| `backend/responder.py` | Templates that turn numbers into sentences; advisories |
| `backend/bot.py` | **The router**: ties all of the above together; builds the trace |
| `backend/main.py` | FastAPI: `POST /api/chat`, `GET /api/health`, serves the frontend |
| `frontend/` | Single-page chat UI (no build step) |
| `data/intents.csv` | 174 labelled training sentences, 8 intents |
| `data/knowledge.json` | 30 knowledge passages (title, example questions, text, source) |
| `data/cities.txt` | Gazetteer of well-known place names |
| `data/test_questions.csv` | 52 held-out test questions (never used for training) |
| `scripts/evaluate.py` | Metrics for the report |
| `scripts/chat_cli.py` | Terminal chat with trace output |

---

## 3. Decision log

Each decision lists **what** we chose, **why**, and **what we rejected**.

### D1. Hybrid router instead of a single model
- **Chose:** an intent classifier that routes each question to a live-data pipeline or a retrieval pipeline.
- **Why:** live questions need fresh numbers, which no static corpus can hold. Knowledge questions
  need curated, trustworthy text, which a weather API cannot give. Each half stays simple and testable.
- **Rejected:** *pure RAG with an LLM*: needs API keys or a GPU, can make up numbers, and is harder to
  justify as "our NLP". *Pure FAQ retrieval*: cannot answer anything about today's weather.

### D2. Intent classification: TF-IDF + Logistic Regression
- **Chose:** a scikit-learn pipeline: TF-IDF word 1–2-grams **+** character 2–4-grams → Logistic Regression.
- **Why:** trains in under a second on 174 examples, gives **probabilities** (which we need for the
  confidence threshold in D8), and the features are easy to explain. Character n-grams make it
  tolerant of typos ("forcast", "temprature").
- **Rejected:** *Naive Bayes* (similar accuracy, but its probabilities are poorly calibrated, so worse
  for thresholds); *fine-tuned BERT* (needs a GPU and much more data for little gain on 8 short-text
  classes); *keyword rules only* (brittle; "is it going to pour" has no "rain" keyword).

### D3. Eight intents, with the live side split by topic
- `greeting`, `help`, `knowledge`, `weather_now`, `forecast`, `rain`, `temperature`, `wind`.
- **Why:** splitting the live intents lets the answer focus on what was asked (a rain question gets
  rain probability and mm, not a full forecast). A single `knowledge` intent is enough because the
  retriever, not the classifier, picks the specific topic.

### D4. Place extraction: gazetteer → pattern → geocoding check
- **Chose:** three rules in order: (1) a list of known cities, matched directly, which also tries a
  two-word extension such as "navi mumbai"; (2) the words after "in/at/near/for…", stopping at
  date or weather words; (3) capitalised words. Rules 2 and 3 are accepted only if the Open-Meteo
  geocoder recognises the place.
- **Why:** works for any town in the world without training a NER model, and the geocoder acts as a
  validator that removes false positives. If a name exists in several countries, India is preferred
  (`PREFERRED_COUNTRY=IN`).
- **Rejected:** *spaCy NER*: needs a model download, often misses lowercase Indian place names
  ("weather in pune"), and we would still need geocoding for coordinates.

### D5. Date extraction: regex → day offsets
- **Chose:** regular expressions for today/tonight/now, tomorrow, day after tomorrow, weekday names,
  weekend, this/next week, and "next N days", mapped to **day offsets** (0 = today …
  6), which index directly into the 7-day forecast arrays.
- **Why:** a small, closed set of expressions; fully predictable; no library needed.
- **Rejected:** `dateparser` / `duckling`: heavier, and overkill for a 7-day window.

### D6. Live data source: Open-Meteo
- **Chose:** Open-Meteo geocoding + forecast APIs.
- **Why:** free, **no API key**, no sign-up, global coverage, and returns exactly the variables we need
  (WMO weather code, temperature min/max, precipitation sum and probability, wind and gusts).
  Responses are cached for 10 minutes; geocoding results are cached for the process lifetime.
- **Rejected:** *OpenWeatherMap* (needs a key, and the free tier is limited); *scraping IMD pages*
  (fragile HTML, no stable API). Answers point users to IMD for **official** warnings.

### D7. Knowledge base and retrieval
- **Chose:** 30 hand-curated passages in `knowledge.json`, each with a title, **example questions**,
  the answer text and a source line. Default retriever: **TF-IDF + cosine similarity**, with stop-word
  removal and a tiny **suffix-stripping stemmer** (flooding → flood, cyclones → cyclone).
  An **embedding retriever** (sentence-transformers `all-MiniLM-L6-v2`) can be switched on with
  `RETRIEVER=embedding`.
- **Why:** indexing the example questions alongside the text closes the gap between how people
  ask and how guidance documents are written. TF-IDF needs no extra installs and is easy to explain.
  Both retrievers share one interface, so the report can compare them (`scripts/evaluate.py`).
- **Why the answer is the passage itself (extractive):** every sentence is a vetted statement. Nothing
  is generated, so nothing can be made up.
- **Rejected:** *vector database (FAISS/Chroma)*: unnecessary for 30 documents; *extractive span QA
  (SQuAD models)*: passages are already short, and span extraction often drops important context
  such as the safety steps.

### D8. Confidence thresholds and fallbacks
- Intent confidence **< 0.35** → don't trust the label; try knowledge retrieval instead.
- Retrieval score **< 0.12** (TF-IDF) / **< 0.35** (embeddings) → reply "I'm not sure" with example
  questions instead of a wrong answer.
- Live intent but **no place found** → ask "Which city?" and remember the pending intent and date.
- **Why:** for a public-safety assistant, a wrong confident answer is worse than "I don't know".
  All thresholds are in `backend/config.py` and can be set with environment variables.

### D9. Template-based answers, using IMD vocabulary
- **Chose:** templates that fill in API numbers, and describe them with **IMD terms** (e.g. 12 mm/24 h
  → "light rain"; IMD rainfall bands) and simple wind bands.
- **Advisories:** if the forecast crosses a threshold (≥40°C, ≤4°C, ≥64.5 mm, gusts ≥62 km/h,
  thunderstorm codes), a warning line is added **and** a follow-up chip links to the related
  knowledge passage (e.g. heatwave safety). This joins the two halves of the hybrid together.
- **Rejected:** *LLM generation*: more fluent, but numbers could be made up and answers are not reproducible.

### D10. Conversation memory without server state
- **Chose:** the server is **stateless**. Each reply returns a small `context` object (last place, last
  live intent, last date, pending question), which the frontend sends back with the next message.
- **Enables:** "Will it rain in Pune tomorrow?" → "what about the weekend?" → "and Delhi?". Short
  follow-ups that contain only a date or a place reuse the previous intent (elliptical follow-up).
- **Why:** no database or sessions; restarting the server loses nothing; easy to explain.

### D11. FastAPI backend + vanilla HTML/CSS/JS frontend
- **Chose:** FastAPI with one JSON endpoint; a single static page (≈150 lines of JS) served by the same process.
- **Why:** clean separation between the NLP engine and the UI; any other client (mobile app,
  Telegram bot) could reuse `/api/chat`; there is no build step and only one command to run.
- **Rejected:** *Streamlit*: quicker to write, but mixes UI and logic and makes custom chat UX
  (chips, collapsible trace) harder. *React*: overkill for one screen.

### D12. Built-in explainability ("How I answered")
- Every reply carries a `trace`: normalised text, intent + top-3 probabilities, route, extracted
  place (and which rule found it), date, and retrieval scores. The UI shows it under each answer.
- **Why:** it lets users and evaluators see *why* the bot answered the way it did, which helps
  debugging, the demo, and the viva.

### D13. Train at startup, no saved model files
- The intent model trains from `intents.csv` in under a second when the server starts.
- **Why:** editing the CSV changes the model immediately, and there is no stale `.pkl` to keep in sync. If the
  dataset ever grows large, switch to training once and loading a `joblib` file.

---

## 4. Evaluation (run `python -m scripts.evaluate`)

Results at the time of writing:

| Component | Metric | Result |
|---|---|---|
| Intent classifier | 5-fold cross-validation on training data (174 sentences) | **0.80** ± 0.08 |
| Intent classifier | Accuracy on 52 held-out test questions | **1.00** |
| Retrieval (TF-IDF + stemming) | Top-1 / Top-3 / MRR on 27 knowledge questions | **0.96 / 1.00 / 0.98** |
| Retrieval (embeddings) | same | run after installing `requirements-embeddings.txt` |

Notes for the report:
- CV accuracy is lower than test accuracy because the CV folds hold out ~35 of only 174 training
  sentences, so some phrasings appear in no training fold. More training sentences would close the gap.
- Two training sentences ("is a storm coming to chennai", "will there be thunder and lightning in delhi
  tonight") were added after the first test run missed "is a thunderstorm coming to Patna". The
  test question itself was not added, but report this honestly or create a fresh test set.
- The test set is small. Adding more test questions (especially from real users) is the
  quickest way to make the numbers more convincing.

## 5. Known limitations and future work

- **Knowledge corpus is small (30 passages)** and paraphrased from public IMD/NDMA guidance.
  Verify the figures against the latest official documents before submission.
- **Not an official warning service.** Live answers come from a global forecast model, not IMD
  district warnings. Future work: ingest IMD/RSMC bulletins (RSS/PDF) into the knowledge base.
- English only. Future work: Hindi and other Indian languages (a multilingual embedding model, or
  translating input before classification).
- Date handling covers the next 7 days only; no past weather or historical climate statistics.
- Place extraction can miss lowercase names that do not follow a preposition and are not in the
  gazetteer (e.g. "barmer weather").
- Optional upgrades: switch on embedding retrieval; add an LLM layer that **only rephrases** the
  retrieved passage or the template output; voice input; a satellite-image explainer.
