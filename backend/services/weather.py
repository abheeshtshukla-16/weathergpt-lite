"""Live data: Open-Meteo geocoding and forecast APIs (free, no API key needed)."""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Optional

import requests

from .. import config

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather codes -> plain language
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy with rime frost",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "moderate rain", 65: "heavy rain",
    66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light rain showers", 81: "rain showers", 82: "violent rain showers",
    85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


class WeatherServiceError(Exception):
    pass


def describe_code(code) -> str:
    return WMO_CODES.get(int(code), "mixed conditions") if code is not None else "unknown"


@lru_cache(maxsize=512)
def geocode(name: str) -> Optional[dict]:
    """Place name -> {name, region, country, lat, lon}; None if unknown."""
    if not name or len(name) < 2:
        return None
    try:
        r = requests.get(GEOCODE_URL, params={"name": name, "count": 5, "language": "en", "format": "json"},
                         timeout=config.HTTP_TIMEOUT_SECONDS)
        r.raise_for_status()
        results = r.json().get("results") or []
    except requests.RequestException as e:
        raise WeatherServiceError(f"Geocoding failed: {e}") from e
    if not results:
        return None
    preferred = [p for p in results if p.get("country_code") == config.PREFERRED_COUNTRY]
    best = preferred[0] if preferred else results[0]
    return {
        "name": best["name"],
        "region": best.get("admin1", ""),
        "country": best.get("country", ""),
        "lat": best["latitude"],
        "lon": best["longitude"],
    }


_forecast_cache: dict = {}


def get_forecast(lat: float, lon: float) -> dict:
    key = (round(lat, 2), round(lon, 2))
    hit = _forecast_cache.get(key)
    if hit and time.time() - hit[0] < config.FORECAST_CACHE_SECONDS:
        return hit[1]
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
                   "weather_code,wind_speed_10m,wind_gusts_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,wind_speed_10m_max,wind_gusts_10m_max",
        "timezone": "auto",
        "forecast_days": config.FORECAST_DAYS,
    }
    try:
        r = requests.get(FORECAST_URL, params=params, timeout=config.HTTP_TIMEOUT_SECONDS)
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        raise WeatherServiceError(f"Forecast request failed: {e}") from e
    _forecast_cache[key] = (time.time(), data)
    return data
