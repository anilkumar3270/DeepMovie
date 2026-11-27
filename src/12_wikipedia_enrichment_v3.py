"""
DeepMovie - Wikipedia + Poster Enrichment v3

Improvement over v2:
- Tries direct Wikipedia page candidates BEFORE search.
- Uses exact title, "<title> (film)", "<title> (<year> film)" and
  "<title> (film)" variants.
- Tries the movie's native-language Wikipedia and English Wikipedia.
- Validates direct candidates using page metadata / summary and Wikidata.
- Fetches Wikipedia lead thumbnail/poster.
- Falls back to an existing poster field if Wikipedia has no image.
- Keeps cache and resumable checkpoints.
- Does NOT modify embeddings or FAISS.

Test:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment_v3.py --test_titles

Then:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment_v3.py --limit 50
"""

import argparse
import json
import re
import time
from pathlib import Path
from difflib import SequenceMatcher
from urllib.parse import quote

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "indian_movies_clean.csv"
OUTPUT_PATH = ROOT / "data" / "indian_movies_wiki_enriched_v3.csv"
CACHE_PATH = ROOT / "data" / "wiki_enrichment_cache_v3.json"

REQUEST_TIMEOUT = 15
SLEEP_SECONDS = 0.12
CONFIDENCE_THRESHOLD = 0.78

LANG_WIKI = {
    "hindi": "hi",
    "telugu": "te",
    "tamil": "ta",
    "malayalam": "ml",
    "kannada": "kn",
}

USER_AGENT = (
    "DeepMovie/1.0 "
    "(educational movie-search project; Wikipedia metadata enrichment)"
)

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_title(text):
    text = clean_text(text).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_similarity(a, b):
    a = normalize_title(a)
    b = normalize_title(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def year_value(value):
    try:
        if pd.isna(value) or clean_text(value) == "":
            return None
        return int(float(value))
    except Exception:
        return None


def get_existing_poster(row):
    # Existing dataset fields vary between sources.
    for col in ["poster_url", "poster_path", "Poster_Link", "poster"]:
        if col in row.index:
            value = clean_text(row.get(col))
            if value and value.lower() not in {"nan", "none", "null"}:
                return value
    return ""


def page_summary(page_title, lang_code):
    url = (
        f"https://{lang_code}.wikipedia.org/api/rest_v1/page/summary/"
        f"{quote(page_title.replace(' ', '_'))}"
    )
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return None
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def direct_page(page_title, lang_code):
    """
    Direct summary lookup is important for titles such as Khaleja where
    generic search can fail to return the known article.
    """
    data = page_summary(page_title, lang_code)
    time.sleep(SLEEP_SECONDS)
    if not data:
        return None

    actual_title = clean_text(data.get("title")) or page_title
    return {
        "title": actual_title,
        "description": clean_text(data.get("description")),
        "extract": clean_text(data.get("extract")),
        "thumbnail": clean_text((data.get("thumbnail") or {}).get("source")),
        "originalimage": clean_text(
            (data.get("originalimage") or {}).get("source")
        ),
        "wikibase_item": clean_text(data.get("wikibase_item")),
        "content_urls": data.get("content_urls") or {},
        "source": "direct",
    }


def search_pages(title, lang_code):
    url = f"https://{lang_code}.wikipedia.org/w/rest.php/v1/search/page"
    try:
        response = session.get(
            url,
            params={"q": title, "limit": 10},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code != 200:
            return []
        data = response.json()
        return data.get("pages", []) or []
    except (requests.RequestException, ValueError):
        return []


def wikidata_entity(qid):
    if not qid:
        return None

    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbgetentities",
        "ids": qid,
        "format": "json",
        "props": "claims|labels|descriptions",
        "languages": "en",
    }

    try:
        response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return None
        data = response.json()
        return data.get("entities", {}).get(qid)
    except (requests.RequestException, ValueError):
        return None


def wikidata_years(entity):
    years = []
    if not entity:
        return years

    for claim in entity.get("claims", {}).get("P577", []):
        try:
            value = claim["mainsnak"]["datavalue"]["value"]["time"]
            match = re.search(r"([12]\d{3})", value)
            if match:
                years.append(int(match.group(1)))
        except (KeyError, TypeError, AttributeError):
            pass
    return years


def is_film(entity, description=""):
    desc = clean_text(
        (entity or {}).get("descriptions", {}).get("en", {}).get("value", "")
    ).lower()
    desc += " " + clean_text(description).lower()
    return any(
        token in desc
        for token in ["film", "movie", "television film", "short film"]
    )


def score_candidate(movie_title, movie_year, movie_language, candidate):
    page_title = candidate["title"]
    description = candidate.get("description", "")
    extract = candidate.get("extract", "")

    sim = title_similarity(movie_title, page_title)
    normalized_movie = normalize_title(movie_title)
    normalized_page = normalize_title(page_title)

    score = 0.70 * sim

    if normalized_movie == normalized_page:
        score += 0.20

    text = f"{description} {extract}".lower()

    if "film" in text or "movie" in text:
        score += 0.06

    # Strong year signal from the article text.
    if movie_year:
        year_strings = re.findall(r"\b(18\d{2}|19\d{2}|20\d{2}|21\d{2})\b", text)
        years = {int(y) for y in year_strings}
        if movie_year in years:
            score += 0.15

    # Native-language Wikipedia is useful evidence for our catalog.
    if movie_language:
        expected = LANG_WIKI.get(movie_language.lower())
        if expected and candidate.get("lang_code") == expected:
            score += 0.04

    return score


def candidate_from_direct(data, lang_code):
    if not data:
        return None
    data["lang_code"] = lang_code
    return data


def candidate_from_search(page, lang_code):
    return {
        "title": clean_text(page.get("title") or page.get("key")),
        "description": clean_text(page.get("description")),
        "extract": clean_text(page.get("excerpt")),
        "thumbnail": clean_text((page.get("thumbnail") or {}).get("url")),
        "originalimage": "",
        "wikibase_item": clean_text(page.get("wikibase_item")),
        "content_urls": {},
        "source": "search",
        "lang_code": lang_code,
    }


def candidate_queries(title, year):
    queries = []
    for value in [
        title,
        f"{title} (film)",
        f"{title} ({year} film)" if year else "",
        f"{title} film",
    ]:
        value = clean_text(value)
        if value and value not in queries:
            queries.append(value)
    return queries


def enrich_movie(row):
    title = clean_text(row.get("title"))
    language = clean_text(row.get("language")).lower()
    movie_year = year_value(row.get("year"))

    if not title:
        return {"wiki_status": "no_title", "wiki_error": "missing title"}

    preferred = LANG_WIKI.get(language)
    languages = []
    if preferred:
        languages.append(preferred)
    if "en" not in languages:
        languages.append("en")

    candidates = {}

    # ---------------------------------------------------------
    # 1. DIRECT LOOKUP FIRST
    # ---------------------------------------------------------
    for lang_code in languages:
        for query in candidate_queries(title, movie_year):
            data = direct_page(query, lang_code)
            if not data:
                continue

            candidate = candidate_from_direct(data, lang_code)
            key = (
                lang_code,
                normalize_title(candidate["title"]),
            )
            candidates[key] = candidate

            # Exact title direct hit is worth keeping, but don't stop
            # until year/film validation has had a chance.
            if normalize_title(candidate["title"]) == normalize_title(title):
                break

    # ---------------------------------------------------------
    # 2. SEARCH FALLBACK
    # ---------------------------------------------------------
    if not candidates:
        for lang_code in languages:
            for query in candidate_queries(title, movie_year):
                pages = search_pages(query, lang_code)
                time.sleep(SLEEP_SECONDS)

                for page in pages:
                    candidate = candidate_from_search(page, lang_code)
                    if not candidate["title"]:
                        continue
                    key = (
                        lang_code,
                        normalize_title(candidate["title"]),
                    )
                    candidates[key] = candidate

    if not candidates:
        return {
            "wiki_status": "not_found",
            "wiki_error": "no direct or search result",
            "poster_url": get_existing_poster(row),
        }

    # ---------------------------------------------------------
    # 3. SCORE + WIKIDATA VALIDATION
    # ---------------------------------------------------------
    scored = []

    for candidate in candidates.values():
        score = score_candidate(
            title, movie_year, language, candidate
        )

        qid = candidate.get("wikibase_item", "")
        entity = None
        years = []

        if qid:
            entity = wikidata_entity(qid)
            time.sleep(SLEEP_SECONDS)
            years = wikidata_years(entity)

            if movie_year and movie_year in years:
                score += 0.20

            if is_film(entity, candidate.get("description", "")):
                score += 0.08

        candidate["score"] = score
        candidate["qid"] = qid
        candidate["wikidata_years"] = years
        candidate["is_film"] = is_film(
            entity, candidate.get("description", "")
        )
        scored.append(candidate)

    scored.sort(key=lambda x: x["score"], reverse=True)
    best = scored[0]

    # ---------------------------------------------------------
    # 4. CONFIDENCE GATE
    # ---------------------------------------------------------
    if best["score"] < CONFIDENCE_THRESHOLD:
        return {
            "wiki_status": "low_confidence",
            "wiki_error": (
                f"best={best['title']} score={best['score']:.3f}"
            ),
            "wiki_match_score": round(best["score"], 4),
            "poster_url": get_existing_poster(row),
        }

    # A high-confidence match should be a film-like page.
    if not best["is_film"] and not any(
        x in (
            best.get("description", "") + " " + best.get("extract", "")
        ).lower()
        for x in ["film", "movie"]
    ):
        return {
            "wiki_status": "low_confidence",
            "wiki_error": (
                f"not clearly a film page: {best['title']} "
                f"score={best['score']:.3f}"
            ),
            "wiki_match_score": round(best["score"], 4),
            "poster_url": get_existing_poster(row),
        }

    # ---------------------------------------------------------
    # 5. BUILD FINAL METADATA
    # ---------------------------------------------------------
    wiki_title = best["title"]
    lang_code = best["lang_code"]

    summary = page_summary(wiki_title, lang_code)
    time.sleep(SLEEP_SECONDS)

    if summary:
        thumbnail = clean_text(
            (summary.get("thumbnail") or {}).get("source")
        )
        originalimage = clean_text(
            (summary.get("originalimage") or {}).get("source")
        )
        wiki_summary = clean_text(summary.get("extract"))
        qid = clean_text(summary.get("wikibase_item")) or best["qid"]
        description = clean_text(summary.get("description"))
    else:
        thumbnail = best.get("thumbnail", "")
        originalimage = best.get("originalimage", "")
        wiki_summary = best.get("extract", "")
        qid = best["qid"]
        description = best.get("description", "")

    # Prefer the lead image / original image for a poster-like display.
    poster = thumbnail or originalimage or best.get("thumbnail", "")
    existing_poster = get_existing_poster(row)

    if not poster:
        poster = existing_poster

    wiki_url = (
        f"https://{lang_code}.wikipedia.org/wiki/"
        f"{quote(wiki_title.replace(' ', '_'))}"
    )

    return {
        "wiki_title": wiki_title,
        "wiki_url": wiki_url,
        "wiki_summary": wiki_summary,
        "wiki_description": description,
        "wiki_thumbnail": thumbnail,
        "poster_url": poster,
        "wikidata_id": qid,
        "wiki_language": lang_code,
        "wiki_match_score": round(best["score"], 4),
        "wiki_status": "matched",
        "wiki_error": "",
    }


def cache_key(row):
    return (
        f"{clean_text(row.get('title'))}|"
        f"{clean_text(row.get('year'))}|"
        f"{clean_text(row.get('language'))}"
    ).lower()


def load_cache():
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(cache):
    CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_titles(df):
    requested = [
        "Khaleja",
        "Nuvvu Vasthavani",
        "Ramudu Bheemudu",
        "Rogue",
        "Sikandar",
        "Gopi Kishan",
        "Saajan Chale Sasural",
        "Coffee Bloom",
        "Vidiyum Munn",
        "Olappeeppi",
    ]

    print("=" * 60)
    print("DeepMovie v3 direct-title test")
    print("=" * 60)

    for requested_title in requested:
        matches = df[
            df["title"].astype(str).str.strip().str.lower()
            == requested_title.lower()
        ]

        if len(matches) == 0:
            print(f"\n{requested_title}: NOT IN DATASET")
            continue

        row = matches.iloc[0]
        print(
            f"\n{requested_title} | "
            f"year={clean_text(row.get('year'))} | "
            f"language={clean_text(row.get('language'))}"
        )

        result = enrich_movie(row)

        status = result.get("wiki_status")
        print(f"  status : {status}")

        if status == "matched":
            print(f"  wiki   : {result.get('wiki_title')}")
            print(f"  score  : {result.get('wiki_match_score')}")
            print(f"  poster : {'YES' if result.get('poster_url') else 'NO'}")
            print(f"  url    : {result.get('wiki_url')}")
        else:
            print(f"  detail : {result.get('wiki_error')}")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--test_titles",
        action="store_true",
        help="Test known difficult titles before bulk enrichment.",
    )
    args = parser.parse_args()

    df = pd.read_csv(INPUT_PATH)

    if args.test_titles:
        test_titles(df)
        return

    cache = load_cache()
    output = df.copy()

    columns = [
        "wiki_title",
        "wiki_url",
        "wiki_summary",
        "wiki_description",
        "wiki_thumbnail",
        "poster_url",
        "wikidata_id",
        "wiki_language",
        "wiki_match_score",
        "wiki_status",
        "wiki_error",
    ]

    for col in columns:
        if col not in output.columns:
            output[col] = ""

    uncached = []
    for idx, row in output.iterrows():
        if cache_key(row) not in cache:
            uncached.append(idx)

    if args.limit is not None:
        uncached = uncached[:args.limit]

    print("=" * 60)
    print("DeepMovie Wikipedia + Poster enrichment v3")
    print("=" * 60)
    print(f"Movies in dataset : {len(output):,}")
    print(f"Already cached    : {len(cache):,}")
    print(f"To process now    : {len(uncached):,}")
    print()

    matched = low_conf = not_found = errors = 0

    for n, idx in enumerate(uncached, 1):
        row = output.loc[idx]
        title = clean_text(row.get("title"))
        year = clean_text(row.get("year"))

        print(f"[{n}/{len(uncached)}] {title} ({year})")

        try:
            result = enrich_movie(row)
            cache[cache_key(row)] = result

            for col, value in result.items():
                output.at[idx, col] = value

            status = result.get("wiki_status")

            if status == "matched":
                matched += 1
                print(
                    f"    ✓ matched: {result.get('wiki_title')} "
                    f"| score={result.get('wiki_match_score')}"
                )
                print(
                    f"    🖼 poster: "
                    f"{'yes' if result.get('poster_url') else 'no'}"
                )
            elif status == "low_confidence":
                low_conf += 1
                print(f"    ? {result.get('wiki_error')}")
            elif status == "not_found":
                not_found += 1
                print("    - no suitable Wikipedia page")
            else:
                errors += 1
                print(f"    ! {result.get('wiki_error', 'error')}")

        except Exception as exc:
            errors += 1
            result = {
                "wiki_status": "error",
                "wiki_error": str(exc),
                "poster_url": get_existing_poster(row),
            }
            cache[cache_key(row)] = result
            for col, value in result.items():
                output.at[idx, col] = value
            print(f"    ! error: {exc}")

        if n % 10 == 0:
            save_cache(cache)
            output.to_csv(
                OUTPUT_PATH, index=False, encoding="utf-8-sig"
            )
            print("    [checkpoint saved]")

    save_cache(cache)
    output.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print()
    print("=" * 60)
    print("ENRICHMENT COMPLETE")
    print("=" * 60)
    print(f"Matched this run : {matched}")
    print(f"Low confidence   : {low_conf}")
    print(f"Not found        : {not_found}")
    print(f"Errors           : {errors}")
    print(f"Output           : {OUTPUT_PATH}")
    print(f"Cache            : {CACHE_PATH}")
    print()
    print("IMPORTANT: movie_embeddings.npy and movie_faiss.index were not modified.")


if __name__ == "__main__":
    main()
