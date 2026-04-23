from __future__ import annotations

import os
import urllib.error
import urllib.parse
import urllib.request

import json


OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_weather(city: str, api_key: str | None = None, timeout: int = 3) -> dict[str, object]:
    city = city.strip()
    if not city:
        return {"available": False, "error": "City was not provided."}

    api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {
            "available": False,
            "error": "Weather API key is not configured. Set OPENWEATHER_API_KEY.",
        }

    query = urllib.parse.urlencode({"q": city, "appid": api_key, "units": "metric"})
    url = f"{OPENWEATHER_URL}?{query}"

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"available": False, "error": f"Weather lookup failed: HTTP {exc.code}."}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"available": False, "error": f"Weather lookup failed: {exc}."}

    if str(payload.get("cod")) != "200":
        message = payload.get("message", "unknown weather API error")
        return {"available": False, "error": f"Weather lookup failed: {message}."}

    return {
        "available": True,
        "city": payload.get("name", city),
        "temperature": payload["main"]["temp"],
        "humidity": payload["main"]["humidity"],
        "condition": payload["weather"][0]["description"],
    }
