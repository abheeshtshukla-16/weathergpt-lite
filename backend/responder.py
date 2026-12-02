"""Step 5 (live route): turn raw API numbers into short, plain-language answers.

Template-based natural language generation: every sentence is predictable and can be
traced back to a number from the API. IMD terms (rainfall categories, wind strength)
are reused so that the live answers and the knowledge base speak the same language.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

from .services.weather import describe_code

SOURCE_LIVE = "Open-Meteo forecast data. For official warnings, check IMD (mausam.imd.gov.in)."


# ---------- small helpers ----------
def place_label(place: dict) -> str:
    extra = place.get("region") if place.get("country") == "India" else place.get("country")
    return f"{place['name']}, {extra}" if extra and extra != place["name"] else place["name"]


def day_label(date_str: str, offset: int) -> str:
    if offset == 0:
        return "Today"
    if offset == 1:
        return "Tomorrow"
    return dt.date.fromisoformat(date_str).strftime("%a %d %b")


def rain_category(mm: float) -> str:
    """IMD 24-hour rainfall categories."""
    if mm < 0.1:
        return "no rain"
    if mm < 2.5:
        return "very light rain"
    if mm < 15.6:
        return "light rain"
    if mm < 64.5:
        return "moderate rain"
    if mm < 115.6:
        return "heavy rain"
    if mm < 204.5:
        return "very heavy rain"
    return "extremely heavy rain"


def wind_category(kmh: float) -> str:
    if kmh < 20:
        return "light"
    if kmh < 40:
        return "moderate"
    if kmh < 62:
        return "strong"
    return "very strong (gale force)"


def rain_verdict(prob: Optional[float]) -> str:
    if prob is None:
        return "rain chances are unknown"
    if prob >= 70:
        return "rain is likely"
    if prob >= 40:
        return "rain is possible"
    if prob >= 15:
        return "a little rain is possible but unlikely"
    return "rain is not expected"


def _daily(fc: dict, i: int) -> dict:
    d = fc["daily"]
    return {
        "date": d["time"][i],
        "code": d["weather_code"][i],
        "tmax": d["temperature_2m_max"][i],
        "tmin": d["temperature_2m_min"][i],
        "rain_mm": d["precipitation_sum"][i] or 0.0,
        "rain_prob": d["precipitation_probability_max"][i],
        "wind": d["wind_speed_10m_max"][i],
        "gust": d["wind_gusts_10m_max"][i],
    }


def _round(x) -> str:
    return f"{x:.0f}" if x is not None else "?"


# ---------- advisories: link live data to the knowledge base ----------
def advisories(days: list) -> tuple:
    notes, followups = [], []
    if any((d["tmax"] or 0) >= 40 for d in days):
        notes.append("⚠️ Very hot (40°C or more): avoid the afternoon sun and keep drinking water.")
        followups.append("What should I do during a heatwave?")
    if any(d["tmin"] is not None and d["tmin"] <= 4 for d in days):
        notes.append("⚠️ Very cold nights (4°C or less): dress in layers.")
        followups.append("How to protect myself during a cold wave?")
    if any(d["rain_mm"] >= 64.5 for d in days):
        notes.append("⚠️ Heavy rain possible: watch out for waterlogging and flooding.")
        followups.append("What to do in a flood?")
    if any((d["gust"] or 0) >= 62 for d in days):
        notes.append("⚠️ Very strong wind gusts: secure loose objects and avoid the sea.")
        followups.append("How should I prepare for a cyclone?")
    if any(d["code"] in (95, 96, 99) for d in days):
        notes.append("⚡ Thunderstorms expected: stay indoors when you hear thunder.")
        followups.append("How to stay safe from lightning?")
    return notes, followups


# ---------- one function per live intent ----------
def answer_live(intent: str, place: dict, fc: dict, date: Optional[dict]) -> dict:
    where = place_label(place)
    is_now = date is None or date.get("now")
    n_days = len(fc["daily"]["time"])

    if intent == "forecast":
        offsets = date["days"] if date and not date.get("now") else [0, 1, 2]
    else:
        offsets = date["days"] if date else [0]
    offsets = [o for o in offsets if o < n_days] or [0]
    days = [_daily(fc, o) for o in offsets]
    cur = fc.get("current", {})

    if intent == "weather_now" or (intent == "rain" and date and date.get("now")):
        text = (f"Right now in {where}: {describe_code(cur.get('weather_code'))}, "
                f"{_round(cur.get('temperature_2m'))}°C (feels like {_round(cur.get('apparent_temperature'))}°C), "
                f"humidity {_round(cur.get('relative_humidity_2m'))}%, "
                f"wind {_round(cur.get('wind_speed_10m'))} km/h.")
        if intent == "rain":
            p = cur.get("precipitation") or 0
            text += " It is raining at the moment." if p > 0 else " It is not raining at the moment."
        d0 = days[0]
        text += f"\nToday: {_round(d0['tmin'])}–{_round(d0['tmax'])}°C, {rain_verdict(d0['rain_prob'])}."

    elif intent == "forecast":
        lines = [f"Forecast for {where}:"]
        for o, d in zip(offsets, days):
            lines.append(f"• {day_label(d['date'], o)}: {describe_code(d['code'])}, "
                         f"{_round(d['tmin'])}–{_round(d['tmax'])}°C, "
                         f"{_round(d['rain_prob'])}% chance of rain")
        text = "\n".join(lines)

    elif intent == "rain":
        if len(days) == 1:
            d, o = days[0], offsets[0]
            text = f"{day_label(d['date'], o)} in {where}: {rain_verdict(d['rain_prob'])} ({_round(d['rain_prob'])}% chance)."
            if d["rain_mm"] >= 0.1:
                text += f" About {d['rain_mm']:.1f} mm expected, which is {rain_category(d['rain_mm'])} by IMD categories."
            if (d["rain_prob"] or 0) >= 40:
                text += " Carry an umbrella. ☂️"
        else:
            lines = [f"Rain outlook for {where}:"]
            for o, d in zip(offsets, days):
                lines.append(f"• {day_label(d['date'], o)}: {_round(d['rain_prob'])}% chance, "
                             f"{d['rain_mm']:.1f} mm ({rain_category(d['rain_mm'])})")
            text = "\n".join(lines)

    elif intent == "temperature":
        if is_now:
            d = days[0]
            text = (f"It is {_round(cur.get('temperature_2m'))}°C in {where} right now "
                    f"(feels like {_round(cur.get('apparent_temperature'))}°C). "
                    f"Today's range: {_round(d['tmin'])}°C to {_round(d['tmax'])}°C.")
        else:
            lines = [f"Temperature in {where}:"]
            for o, d in zip(offsets, days):
                lines.append(f"• {day_label(d['date'], o)}: low {_round(d['tmin'])}°C, high {_round(d['tmax'])}°C")
            text = "\n".join(lines)

    else:  # wind
        if is_now:
            w = cur.get("wind_speed_10m") or 0
            text = (f"Wind in {where} right now: {_round(w)} km/h ({wind_category(w)}), "
                    f"gusts up to {_round(cur.get('wind_gusts_10m'))} km/h.")
        else:
            lines = [f"Wind in {where}:"]
            for o, d in zip(offsets, days):
                lines.append(f"• {day_label(d['date'], o)}: up to {_round(d['wind'])} km/h "
                             f"({wind_category(d['wind'] or 0)}), gusts {_round(d['gust'])} km/h")
            text = "\n".join(lines)

    notes, followups = advisories(days)
    if notes:
        text += "\n\n" + "\n".join(notes)
    return {"answer": text, "source": SOURCE_LIVE, "followups": followups}
