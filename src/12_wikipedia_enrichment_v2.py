"""
DeepMovie - Improved Wikipedia + Poster Enrichment

Purpose:
- Match Indian movies to the correct Wikipedia article using title + year + language.
- Fetch a Wikipedia lead thumbnail when available.
- Keep a safe confidence threshold so bad matches are not stored as matches.
- Fall back to the existing poster URL from the dataset when Wikipedia has no image.
- Cache results so the script can be resumed.
- Does NOT modify embeddings or the FAISS index.

Run a small test first:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment_v2.py --limit 50

Then inspect:
    data\indian_movies_wiki_enriched_v2.csv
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
OUTPUT_PATH = ROOT / "data" / "indian_movies_wiki_enriched_v2.csv"
CACHE_PATH = ROOT / "data" / "wiki_enrichment_cache_v2.json"

SEARCH_LIMIT = 10
REQUEST_TIMEOUT = 15
SLEEP_SECONDS = 0.15
CONFIDENCE_THRESHOLD = 0.78

LANG_WIKI = {
    "hindi": "en",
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
    text = re.sub(r"[^a-z0-9\u0900-\u0dff\u0b80-\u0bff\u0c00-\u0c7f\u0d80-\u0dff]+", " ", text)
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


def extract_year_from_text(text):
    text = clean_text(text)
    years = re.findall(r"\b(18\d{2}|19\d{2}|20\d{2}|21\d{2})\b", text)
    return [int(y) for y in years]


def wikipedia_search(title, lang_code, extra=""):
    """
    Search a specific Wikipedia language edition.

    The REST search response provides title, description and a reduced
    thumbnail when the article has a lead image.
    """
    base = f"https://{lang_code}.wikipedia.org/w/rest.php/v1/search/page"
    query = f"{title} {extra}".strip()

    try:
        response = session.get(
            base,
            params={"q": query, "limit": SEARCH_LIMIT},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code != 200:
            return []

        payload = response.json()
        return payload.get("pages", []) or []

    except requests.RequestException:
        return []
    except ValueError:
        return []


def wikipedia_summary(title, lang_code):
    url = (
        f"https://{lang_code}.wikipedia.org/api/rest_v1/page/summary/"
        f"{quote(title.replace(' ', '_'))}"
    )

    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return None
        return response.json()
    except (requests.RequestException, ValueError):
        return None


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

    claims = entity.get("claims", {})
    for claim in claims.get("P577", []):  # publication/release date
        try:
            time_value = claim["mainsnak"]["datavalue"]["value"]["time"]
            match = re.search(r"([12]\d{3})", time_value)
            if match:
                years.append(int(match.group(1)))
        except (KeyError, TypeError, AttributeError):
            continue

    return years


def wikidata_is_film(entity):
    """
    Lightweight check using P31 (instance of). We deliberately avoid
    hard-coding a large ontology tree; descriptions are also considered.
    """
    if not entity:
        return False

    descriptions = entity.get("descriptions", {})
    desc = clean_text(
        descriptions.get("en", {}).get("value", "")
    ).lower()

    film_words = [
        "film",
        "movie",
        "television film",
        "short film",
    ]
    return any(word in desc for word in film_words)


def make_candidate(movie_title, movie_year, movie_language, page, lang_code):
    page_title = clean_text(page.get("title") or page.get("key"))
    description = clean_text(page.get("description"))
    excerpt = clean_text(page.get("excerpt"))

    sim = title_similarity(movie_title, page_title)

    # Exact normalized title is a very strong signal.
    exact = normalize_title(movie_title) == normalize_title(page_title)

    score = 0.0
    score += 0.68 * sim

    if exact:
        score += 0.18

    description_lower = description.lower()
    film_description = any(
        x in description_lower
        for x in ["film", "movie", "television film", "short film"]
    )
    if film_description:
        score += 0.08

    # Language-specific Wikipedia is a useful signal for our Indian catalog.
    if movie_language and lang_code == LANG_WIKI.get(movie_language.lower()):
        score += 0.04

    # Candidate year can come from the snippet before we make a Wikidata call.
    candidate_years = extract_year_from_text(
        f"{description} {excerpt} {page_title}"
    )
    year_match = False
    if movie_year and candidate_years:
        year_match = movie_year in candidate_years
        if year_match:
            score += 0.12

    return {
        "page": page,
        "lang_code": lang_code,
        "title_similarity": sim,
        "exact_title": exact,
        "film_description": film_description,
        "year_match": year_match,
        "score": score,
    }


def enrich_movie(row):
    title = clean_text(row.get("title"))
    language = clean_text(row.get("language")).lower()
    movie_year = year_value(row.get("year"))

    if not title:
        return {
            "wiki_status": "no_title",
            "wiki_error": "missing movie title",
        }

    # Search the most relevant Indian-language wiki first, then English.
    preferred = LANG_WIKI.get(language)
    languages = []
    if preferred:
        languages.append(preferred)
    if "en" not in languages:
        languages.append("en")

    all_candidates = []

    for lang_code in languages:
        # Two searches improve recall without becoming too expensive.
        for extra in ["", "film"]:
            pages = wikipedia_search(title, lang_code, extra=extra)
            for page in pages:
                candidate = make_candidate(
                    title, movie_year, language, page, lang_code
                )
                all_candidates.append(candidate)

            time.sleep(SLEEP_SECONDS)

    # Deduplicate candidates by wiki language + title.
    unique = {}
    for c in all_candidates:
        key = (c["lang_code"], normalize_title(c["page"].get("title", "")))
        if key not in unique or c["score"] > unique[key]["score"]:
            unique[key] = c

    candidates = list(unique.values())
    candidates.sort(key=lambda x: x["score"], reverse=True)

    if not candidates:
        return {
            "wiki_status": "not_found",
            "wiki_error": "no Wikipedia search results",
        }

    # Validate the strongest candidates with Wikidata when a Q-ID is present.
    validated = []
    for candidate in candidates[:5]:
        page = candidate["page"]
        qid = page.get("wikibase_item")

        if qid:
            entity = wikidata_entity(qid)
            years = wikidata_years(entity)
            candidate["qid"] = qid
            candidate["wikidata_years"] = years
            candidate["is_film"] = wikidata_is_film(entity)

            if movie_year and movie_year in years:
                candidate["score"] += 0.18
                candidate["year_match"] = True

            if candidate["is_film"]:
                candidate["score"] += 0.08

        validated.append(candidate)
        time.sleep(SLEEP_SECONDS)

    validated.sort(key=lambda x: x["score"], reverse=True)
    best = validated[0]

    # Confidence gate: do not accept obviously wrong people/articles.
    if best["score"] < CONFIDENCE_THRESHOLD:
        return {
            "wiki_status": "low_confidence",
            "wiki_error": (
                f"best={best['page'].get('title')} "
                f"score={best['score']:.3f}"
            ),
            "wiki_match_score": round(best["score"], 4),
        }

    page = best["page"]
    lang_code = best["lang_code"]
    page_title = clean_text(page.get("title") or page.get("key"))

    # Fetch the summary to get the lead image reliably.
    summary = wikipedia_summary(page_title, lang_code)
    time.sleep(SLEEP_SECONDS)

    thumbnail = ""
    summary_text = ""
    description = clean_text(page.get("description"))
    qid = page.get("wikibase_item") or best.get("qid", "")

    if summary:
        summary_text = clean_text(summary.get("extract"))
        thumbnail = clean_text(
            (summary.get("thumbnail") or {}).get("source")
        )
        qid = clean_text(summary.get("wikibase_item")) or qid

    if not thumbnail:
        thumbnail = clean_text(
            (page.get("thumbnail") or {}).get("url")
        )
        if thumbnail.startswith("//"):
            thumbnail = "https:" + thumbnail

    wiki_url = (
        f"https://{lang_code}.wikipedia.org/wiki/"
        f"{quote(page_title.replace(' ', '_'))}"
    )

    return {
        "wiki_title": page_title,
        "wiki_url": wiki_url,
        "wiki_summary": summary_text,
        "wiki_description": description,
        "wiki_thumbnail": thumbnail,
        "poster_url": thumbnail,
        "wikidata_id": qid,
        "wiki_language": lang_code,
        "wiki_match_score": round(best["score"], 4),
        "wiki_status": "matched",
        "wiki_error": "",
    }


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


def cache_key(row):
    title = clean_text(row.get("title"))
    year = clean_text(row.get("year"))
    language = clean_text(row.get("language"))
    return f"{title}|{year}|{language}".lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("DeepMovie Wikipedia + Poster enrichment v2")
    print("=" * 60)

    df = pd.read_csv(INPUT_PATH)
    cache = load_cache()

    # Preserve the original dataset and add enrichment columns.
    output = df.copy()

    new_columns = [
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

    for col in new_columns:
        if col not in output.columns:
            output[col] = ""

    # Only process uncached rows.
    uncached = []
    for idx, row in output.iterrows():
        key = cache_key(row)
        if key not in cache:
            uncached.append(idx)

    if args.limit is not None:
        uncached = uncached[:args.limit]

    print(f"Movies in dataset : {len(output):,}")
    print(f"Already cached    : {len(cache):,}")
    print(f"To process now    : {len(uncached):,}")
    print()

    matched = 0
    low_conf = 0
    not_found = 0
    errors = 0

    for n, idx in enumerate(uncached, start=1):
        row = output.loc[idx]
        title = clean_text(row.get("title"))
        year = clean_text(row.get("year"))

        print(f"[{n}/{len(uncached)}] {title} ({year})")

        try:
            result = enrich_movie(row)

            # Existing dataset poster URL is a safe fallback.
            existing_poster = ""
            for col in ["poster_url", "poster_path"]:
                if col in output.columns:
                    existing_poster = clean_text(row.get(col))
                    if existing_poster:
                        break

            if not clean_text(result.get("poster_url")) and existing_poster:
                result["poster_url"] = existing_poster

            cache[cache_key(row)] = result

            for col, value in result.items():
                output.at[idx, col] = value

            status = result.get("wiki_status", "error")

            if status == "matched":
                matched += 1
                print(
                    f"    ✓ matched: {result.get('wiki_title')} "
                    f"| score={result.get('wiki_match_score')}"
                )
                if result.get("poster_url"):
                    print("    🖼 poster: yes")
                else:
                    print("    🖼 poster: no")
            elif status == "low_confidence":
                low_conf += 1
                print(f"    ? low confidence: {result.get('wiki_error')}")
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
            }
            cache[cache_key(row)] = result

            for col, value in result.items():
                output.at[idx, col] = value

            print(f"    ! error: {exc}")

        # Save periodically so a long run can resume safely.
        if n % 10 == 0:
            save_cache(cache)
            output.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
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
