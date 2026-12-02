# WeatherGPT Lite 🌦️

A conversational weather Q&A assistant. Ask in plain English and get plain-language answers:

- **Live weather** for any city: *"Will it rain in Pune tomorrow?"*, *"How hot is it in Jaipur?"*, *"Forecast for Delhi this week"*
- **Weather knowledge and safety**: *"What does an orange alert mean?"*, *"What to do during a cyclone?"*, *"How do I read satellite images?"*

It is a **hybrid NLP system**: an intent classifier routes each question either to a live-data
pipeline (entity extraction → Open-Meteo API → templates) or to a retrieval pipeline (TF-IDF or
embedding search over a curated knowledge base). See **[DECISIONS.md](DECISIONS.md)** for the
architecture and the reasoning behind each choice.

## Quick start

Requires Python 3.9+ and an internet connection (for live weather; no API key needed).

```bash
cd weathergpt-lite
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn backend.main:app --reload
```

Open **http://localhost:8000** and start chatting. Tick **"Show pipeline"** to see how each answer
was produced (intent, confidence, extracted place and date, retrieval scores).

Other ways to run it:

```bash
python -m scripts.chat_cli      # chat in the terminal
python -m scripts.evaluate      # metrics for the report (works offline)
```

### Optional: semantic (embedding) retrieval

```bash
pip install -r requirements-embeddings.txt          # installs sentence-transformers + PyTorch (~1 GB)
RETRIEVER=embedding uvicorn backend.main:app --reload
python -m scripts.evaluate                          # now compares TF-IDF vs embeddings
```

## Project structure

```
weathergpt-lite/
├── backend/
│   ├── main.py              FastAPI app (POST /api/chat, GET /api/health, serves frontend)
│   ├── bot.py               the router: classify → live or knowledge pipeline
│   ├── config.py            paths, thresholds, env settings
│   ├── responder.py         templates for live answers + safety advisories
│   ├── nlp/
│   │   ├── preprocess.py    normalisation, light stemming
│   │   ├── intent.py        TF-IDF + Logistic Regression intent classifier
│   │   ├── entities.py      place + date extraction
│   │   └── retriever.py     TF-IDF / embedding retrievers
│   └── services/weather.py  Open-Meteo geocoding + forecast client
├── frontend/                index.html, style.css, app.js (no build step)
├── data/
│   ├── intents.csv          training data for the intent classifier
│   ├── knowledge.json       knowledge-base passages
│   ├── cities.txt           gazetteer of city names
│   └── test_questions.csv   held-out evaluation set
├── scripts/                 evaluate.py, chat_cli.py
├── DECISIONS.md             architecture + design decisions
└── requirements*.txt
```

## API

```http
POST /api/chat
{"message": "will it rain in pune tomorrow", "context": {}}
```

The response contains `answer`, `title`, `source`, `followups` (suggested questions), `context`
(send it back with the next message so follow-ups like *"and Delhi?"* work), and `trace` (the pipeline steps).

## Extending

| To… | Edit |
|---|---|
| Teach the classifier new phrasings | add rows to `data/intents.csv` (retrains when the server restarts) |
| Add a knowledge topic | add an entry to `data/knowledge.json` (`id`, `title`, `questions`, `text`, `source`) |
| Recognise more cities without a preposition | add names to `data/cities.txt` |
| Tune strictness | `MIN_INTENT_CONFIDENCE`, `MIN_TFIDF_SCORE`, `MIN_EMBEDDING_SCORE` env vars |

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVER` | `tfidf` | `tfidf` or `embedding` |
| `MIN_INTENT_CONFIDENCE` | `0.35` | below this, fall back to knowledge retrieval |
| `MIN_TFIDF_SCORE` / `MIN_EMBEDDING_SCORE` | `0.12` / `0.35` | below this, reply "not sure" |
| `PREFERRED_COUNTRY` | `IN` | preferred country when a place name is ambiguous |

## Disclaimer

Live data comes from the Open-Meteo forecast model. The knowledge base is paraphrased from public IMD
and NDMA guidance. This is a student project, **not an official warning service**. Always follow
IMD and local authority warnings.
