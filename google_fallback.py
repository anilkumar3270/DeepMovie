"""Optional Google fallback.

Uses Google's Programmable Search JSON API only when credentials are present.
Otherwise the module returns a normal Google search URL. No Google scraping is used.
"""
import os
from urllib.parse import quote_plus
import requests


def google_search_url(title, year=""):
    q = f'"{title}" movie {year}'.strip()
    return "https://www.google.com/search?q=" + quote_plus(q)


def google_api_search(title, year="", num=3):
    key = os.getenv("GOOGLE_API_KEY", "")
    cx = os.getenv("GOOGLE_CSE_ID", "")
    if not key or not cx:
        return []
    q = f'"{title}" movie {year}'.strip()
    r = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={"key": key, "cx": cx, "q": q, "num": num},
        timeout=10,
    )
    r.raise_for_status()
    return r.json().get("items", [])


def google_image_search(title, year="", num=3):
    """Return image results when a Google Programmable Search API key/CSE is configured."""
    key = os.getenv("GOOGLE_API_KEY", "")
    cx = os.getenv("GOOGLE_CSE_ID", "")
    if not key or not cx:
        return []
    q = f'"{title}" movie poster {year}'.strip()
    r = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "key": key,
            "cx": cx,
            "q": q,
            "num": num,
            "searchType": "image",
            "safe": "active",
        },
        timeout=10,
    )
    r.raise_for_status()
    return r.json().get("items", [])


def google_poster_url(title, year=""):
    """Best-effort image fallback; returns empty string without API credentials."""
    try:
        items = google_image_search(title, year, num=5)
        for item in items:
            url = item.get("link", "")
            if url.startswith("http"):
                return url
    except Exception:
        pass
    return ""
