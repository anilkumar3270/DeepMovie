import html
import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

CACHE_PATH = Path("data/wiki_live_cache.json")
POSTER_CACHE_PATH = Path("data/poster_cache.json")

CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
POSTER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

UA_HEADERS = {
    "User-Agent": "DeepMovie/1.0 (educational movie search project; mailto:deepmovie@example.org)",
    "Accept-Language": "en-US,en;q=0.9",
}

ALIASES = {
    "coffee bloom": ["Coffee Bloom"],
    "khaleja": ["Khaleja"],
    "nuvvu vasthavani": ["Nuvvu Vasthavani"],
    "gopi kishan": ["Gopi Kishan"],
    "saajan chale sasural": ["Saajan Chale Sasural"],
    "ramudu bheemudu": ["Ramudu Bheemudu (1988 film)"],
    "rogue": ["Rogue (2017 film)"],
    "sikandar": ["Sikandar (1976 film)"],
    "vidiyum munn": ["Vidiyum Munn"],
    "olappeeppi": ["Olapeeppi"],
    "kho kho": ["Kho-Kho (2021 film)"],
    "khadeeja": ["Khadeeja (film)"],
}

# In-memory memory caches for instant response
_MEM_POSTER_CACHE = None
_MEM_WIKI_CACHE = None


def _get_poster_cache():
    global _MEM_POSTER_CACHE
    if _MEM_POSTER_CACHE is None:
        try:
            if POSTER_CACHE_PATH.exists():
                _MEM_POSTER_CACHE = json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
            else:
                _MEM_POSTER_CACHE = {}
        except Exception:
            _MEM_POSTER_CACHE = {}
    return _MEM_POSTER_CACHE


def _get_wiki_cache():
    global _MEM_WIKI_CACHE
    if _MEM_WIKI_CACHE is None:
        try:
            if CACHE_PATH.exists():
                _MEM_WIKI_CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            else:
                _MEM_WIKI_CACHE = {}
        except Exception:
            _MEM_WIKI_CACHE = {}
    return _MEM_WIKI_CACHE


def _save_poster_cache():
    global _MEM_POSTER_CACHE
    if _MEM_POSTER_CACHE is not None:
        try:
            POSTER_CACHE_PATH.write_text(json.dumps(_MEM_POSTER_CACHE, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


def _save_wiki_cache():
    global _MEM_WIKI_CACHE
    if _MEM_WIKI_CACHE is not None:
        try:
            CACHE_PATH.write_text(json.dumps(_MEM_WIKI_CACHE, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


def _norm(text):
    text = str(text or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def generate_cinematic_svg_poster(title, year="", language="", genre=""):
    """
    Generate an elegant, high-contrast cinematic movie poster card in SVG format.
    Guarantees every historical or obscure movie renders an attractive visual.
    """
    title = str(title or "Movie").strip()
    year = str(year or "").strip()
    language = str(language or "").title().strip()
    genre_display = str(genre or "Cinema").replace("|", " • ").strip()
    if len(genre_display) > 26:
        genre_display = genre_display[:23] + "..."

    words = title.split()
    lines = []
    curr = []
    for w in words:
        if sum(len(x) for x in curr) + len(curr) + len(w) <= 15:
            curr.append(w)
        else:
            if curr:
                lines.append(" ".join(curr))
            curr = [w]
    if curr:
        lines.append(" ".join(curr))
    lines = lines[:3]

    start_y = 220 - (len(lines) - 1) * 15
    title_svg = ""
    for i, line in enumerate(lines):
        escaped = html.escape(line)
        title_svg += f'<text x="150" y="{start_y + i*28}" font-family="system-ui, -apple-system, sans-serif" font-size="20" font-weight="800" fill="#ffffff" text-anchor="middle" letter-spacing="-0.5">{escaped}</text>'

    escaped_lang = html.escape(language or "Indian")
    escaped_year = html.escape(str(year or "Cinema"))
    escaped_genre = html.escape(genre_display)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 450" width="300" height="450">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1c1236"/>
      <stop offset="45%" stop-color="#0f1426"/>
      <stop offset="100%" stop-color="#090c16"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="28%" r="65%">
      <stop offset="0%" stop-color="#8b5cf6" stop-opacity="0.38"/>
      <stop offset="100%" stop-color="#000000" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <rect width="300" height="450" fill="url(#bg)" rx="14"/>
  <rect width="300" height="450" fill="url(#glow)" rx="14"/>
  <rect x="2" y="2" width="296" height="446" fill="none" stroke="#372b5c" stroke-width="1.5" rx="13"/>

  <!-- Cinema Art Emblem -->
  <g transform="translate(150, 105)">
    <circle cx="0" cy="0" r="42" fill="#1b1433" stroke="#7c3aed" stroke-width="2"/>
    <path d="M-18 -12 L18 -12 L14 -4 L-14 -4 Z" fill="#c084fc"/>
    <path d="M-18 -2 L18 -2 L18 14 L-18 14 Z" fill="#291b45" stroke="#a855f7" stroke-width="1.5"/>
    <polygon points="-6,2 -6,10 4,6" fill="#facc15"/>
    <circle cx="-10" cy="-8" r="1.5" fill="#ffffff"/>
    <circle cx="0" cy="-8" r="1.5" fill="#ffffff"/>
    <circle cx="10" cy="-8" r="1.5" fill="#ffffff"/>
  </g>

  <!-- Title -->
  {title_svg}

  <!-- Year & Language Badge -->
  <g transform="translate(150, 310)">
    <rect x="-90" y="-14" width="180" height="28" rx="14" fill="#171d33" stroke="#4c1d95" stroke-width="1"/>
    <text x="-45" y="4" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#facc15" text-anchor="middle">★ {escaped_year}</text>
    <text x="40" y="4" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#c4b5fd" text-anchor="middle">{escaped_lang}</text>
  </g>

  <!-- Genre Tag -->
  <g transform="translate(150, 355)">
    <text x="0" y="0" font-family="system-ui, sans-serif" font-size="11" font-weight="500" fill="#94a3b8" text-anchor="middle">{escaped_genre}</text>
  </g>

  <!-- Bottom Brand -->
  <text x="150" y="420" font-family="system-ui, sans-serif" font-size="10" font-weight="600" fill="#64748b" text-anchor="middle" letter-spacing="1.5">DEEPMOVIE ARCHIVE</text>
</svg>"""
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def fetch_omdb_poster(imdb_id="", title="", year=""):
    """Fetch high-res Amazon/IMDb CDN poster from OMDb (fast ~150ms)."""
    imdb_id = str(imdb_id or "").strip()
    title = str(title or "").strip()
    year = str(year or "").split(".")[0].strip()

    if imdb_id.startswith("tt"):
        try:
            r = requests.get(
                f"https://www.omdbapi.com/?i={imdb_id}&apikey=trilogy",
                headers=UA_HEADERS,
                timeout=3,
            ).json()
            p = r.get("Poster")
            if p and p != "N/A" and p.startswith("http"):
                return p
        except Exception:
            pass

    if title:
        try:
            r = requests.get(
                f"https://www.omdbapi.com/?t={quote(title)}&y={year}&apikey=trilogy",
                headers=UA_HEADERS,
                timeout=3,
            ).json()
            p = r.get("Poster")
            if p and p != "N/A" and p.startswith("http"):
                return p
        except Exception:
            pass

    return ""


def _api_get(params):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        timeout=5,
        headers=UA_HEADERS,
    )
    response.raise_for_status()
    return response.json()


def fetch_wiki_infobox_image(page_title):
    """Extract lead/infobox image from a Wikipedia page when pageimages thumbnail is empty."""
    try:
        r = _api_get({
            "action": "parse",
            "format": "json",
            "page": page_title,
            "prop": "images",
        })
        images = r.get("parse", {}).get("images", [])
        for img in images[:4]:
            img_l = img.lower()
            if any(ext in img_l for ext in [".jpg", ".jpeg", ".png", ".webp"]):
                if any(bad in img_l for bad in ["icon", "stub", "logo", "flag", "nuvola", "wikimedia"]):
                    continue
                r_img = _api_get({
                    "action": "query",
                    "format": "json",
                    "titles": f"File:{img}",
                    "prop": "imageinfo",
                    "iiprop": "url",
                })
                for p in r_img.get("query", {}).get("pages", {}).values():
                    infos = p.get("imageinfo", [])
                    if infos and "url" in infos[0]:
                        return infos[0]["url"]
    except Exception:
        pass
    return ""


def _page_lookup(title):
    try:
        data = _api_get({
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "redirects": 1,
            "titles": title,
            "prop": "extracts|pageimages|info|pageprops",
            "exintro": 1,
            "explaintext": 1,
            "inprop": "url",
            "piprop": "thumbnail|original",
            "pithumbsize": 900,
        })
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return None
        page = pages[0]
        poster = (page.get("original") or {}).get("source") or (page.get("thumbnail") or {}).get("source")

        if not poster:
            poster = fetch_wiki_infobox_image(page.get("title", title))

        return {
            "title": page.get("title", ""),
            "summary": page.get("extract", ""),
            "wiki_url": page.get("fullurl") or f"https://en.wikipedia.org/wiki/{quote(page.get('title', ''), safe='')}",
            "poster_url": poster or "",
            "wikidata_id": (page.get("pageprops") or {}).get("wikibase_item", ""),
        }
    except Exception:
        return None


def _search(title, year):
    queries = [
        f"{title} film {year}" if year else f"{title} film",
        title,
    ]
    seen = set()
    for query in queries:
        try:
            data = _api_get({
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "list": "search",
                "srsearch": query,
                "srlimit": 3,
            })
            for item in data.get("query", {}).get("search", []):
                candidate = item.get("title", "")
                if candidate in seen:
                    continue
                seen.add(candidate)
                page = _page_lookup(candidate)
                if page:
                    norm_title = _norm(title)
                    norm_candidate = _norm(candidate)
                    score = 1.0 if norm_title == norm_candidate else 0.0
                    if norm_title in norm_candidate:
                        score = max(score, 0.75)
                    text = _norm(page.get("summary", ""))
                    if "film" in text or "movie" in text:
                        score += 0.10
                    if year and str(year) in page.get("summary", ""):
                        score += 0.15
                    if score >= 0.75:
                        return page
        except Exception:
            pass
    return None


def get_wikipedia_movie(title, year="", language=""):
    title = str(title or "").strip()
    year = str(year or "").split(".")[0].strip()
    language = str(language or "").strip().lower()
    if not title:
        return None

    key = f"{_norm(title)}|{year}|{language}"
    cache = _get_wiki_cache()
    if key in cache and cache[key].get("status") == "matched":
        return cache[key]

    candidates = ALIASES.get(_norm(title), []) + [f"{title} ({year} film)", f"{title} (film)", title]
    result = None

    for candidate in candidates:
        result = _page_lookup(candidate)
        if result and (result.get("summary") or result.get("poster_url")):
            break

    if result is None:
        result = _search(title, year)

    if result is None:
        result = {"status": "not_found", "title": title}
    else:
        result["status"] = "matched"
        result["language"] = language
        result["year"] = year

    cache[key] = result
    _save_wiki_cache()
    return result


def resolve_single_poster(title, year="", language="", genre="", imdb_id="", existing_poster=""):
    """
    Resolve poster using 5-level priority:
    1. Existing dataset poster (if valid http)
    2. In-memory / persistent poster cache
    3. OMDb API (IMDb / Amazon CDN)
    4. Wikipedia live lookup
    5. High-contrast cinematic SVG poster card
    """
    # 1. Existing dataset poster
    if existing_poster and str(existing_poster).startswith("http") and "nan" not in str(existing_poster).lower():
        return str(existing_poster).strip()

    norm_title = _norm(title)
    year_str = str(year or "").split(".")[0].strip()
    cache_key = f"{imdb_id}|{norm_title}|{year_str}"

    poster_cache = _get_poster_cache()
    if cache_key in poster_cache and poster_cache[cache_key]:
        return poster_cache[cache_key]

    # 3. OMDb (fast ~150ms)
    omdb_url = fetch_omdb_poster(imdb_id=imdb_id, title=title, year=year_str)
    if omdb_url:
        poster_cache[cache_key] = omdb_url
        _save_poster_cache()
        return omdb_url

    # 4. Wikipedia
    wiki_data = get_wikipedia_movie(title, year_str, language)
    if wiki_data and wiki_data.get("status") == "matched" and wiki_data.get("poster_url"):
        wiki_url = wiki_data["poster_url"]
        if wiki_url.startswith("http"):
            poster_cache[cache_key] = wiki_url
            _save_poster_cache()
            return wiki_url

    # 5. Dynamic fallback
    svg_poster = generate_cinematic_svg_poster(title, year_str, language, genre)
    poster_cache[cache_key] = svg_poster
    _save_poster_cache()
    return svg_poster


def resolve_posters_batch(movie_dicts, max_workers=8):
    """
    Concurrently resolves posters for a list of movie dictionaries in parallel.
    Uses in-memory cache first, then threads for missing.
    """
    results = {}
    missing_jobs = []

    poster_cache = _get_poster_cache()

    for m in movie_dicts:
        idx = m.get("index")
        existing = m.get("poster_path", "")
        if existing and str(existing).startswith("http") and "nan" not in str(existing).lower():
            results[idx] = str(existing).strip()
            continue

        imdb_id = str(m.get("imdb_id", "")).strip()
        norm_title = _norm(m.get("title", ""))
        year_str = str(m.get("year", "")).split(".")[0].strip()
        cache_key = f"{imdb_id}|{norm_title}|{year_str}"

        if cache_key in poster_cache and poster_cache[cache_key]:
            results[idx] = poster_cache[cache_key]
        else:
            missing_jobs.append(m)

    if missing_jobs:
        def _worker(m):
            idx = m.get("index")
            url = resolve_single_poster(
                title=m.get("title", ""),
                year=m.get("year", ""),
                language=m.get("language", ""),
                genre=m.get("genre", ""),
                imdb_id=m.get("imdb_id", ""),
                existing_poster=m.get("poster_path", ""),
            )
            return idx, url

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for idx, url in executor.map(_worker, missing_jobs):
                results[idx] = url

    return results
