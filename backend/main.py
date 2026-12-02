"""FastAPI server: one JSON endpoint for the chatbot, plus the static frontend.

Run from the project folder:   uvicorn backend.main:app --reload
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .bot import WeatherBot

app = FastAPI(title="WeatherGPT Lite")
bot = WeatherBot()  # trains the intent model and indexes the knowledge base (~1 s)


class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None  # whatever the previous reply returned; the server keeps no state


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    return bot.reply(req.message, req.context)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "retriever": bot.retriever.name,
            "intents": bot.intents.labels, "knowledge_docs": len(bot.docs)}


# Mounted last so that /api/* routes take priority.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
