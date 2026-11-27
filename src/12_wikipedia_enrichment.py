"""
DeepMovie Wikipedia / Wikidata enrichment

Purpose:
    Enrich data/indian_movies_clean.csv with lightweight Wikipedia metadata
    without changing the existing embeddings or FAISS index.

The script is resumable: it saves a cache after every successful lookup.
Start with a small limit to verify matching quality before running more.

Official Wikimedia APIs used:
    - Wikipedia REST search
    - Wikipedia REST page summary

Output:
    data/indian_movies_wiki_enriched.csv
    data/wiki_enrichment_cache.json

Usage:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment.py --limit 50

Then, if results look good:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment.py --limit 500

To attempt the remaining catalog:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment.py
"""

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "indian_movies_clean.csv"
OUTPUT_PATH = ROOT / "data" / "indian_movies_wiki_enriched.csv"
CACHE_PATH = ROOT / "data" / "wiki_enrichment_cache.json"

SEARCH_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page"
SUMMARY_BASE = "https://en.wikipedia.org/api/rest_v1/page/summary/"

HEADERS = {
    "User-Agent": "DeepMovie/1.0 (educational movie-search project)"
}

REQUEST_TIMEOUT = 15
SLEEP_SECONDS = 0.15


def clean(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    if value.lower() == "nan":
        return ""
    return value


def normalize_title(value):
    value = clean(value).lower()
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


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


def search_wikipedia(title, year):
    """
    Search Wikipedia for the movie title and year.
    Returns the best candidate page or None.
    """
    query_title = clean(title)
    if not query_title:
        return None

    year_text = clean(year)
    query = f"{query_title} film"
    if year_text:
        query += f" {year_text}"

    try:
        response = requests.get(
            SEARCH_URL,
            params={"q": query, "limit": 5},
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return {"error": str(exc)}

    pages = data.get("pages", [])
    if not pages:
        return None

    target = normalize_title(query_title)
    target_year = clean(year)

    # Prefer an exact normalized title.
    exact = []
    for page in pages:
        page_title = normalize_title(page.get("title", ""))
        if page_title == target:
            exact.append(page)

    candidates = exact if exact else pages

    # Prefer candidates whose description/title suggests a film/movie
    # and whose title is closest to the requested title.
    def candidate_score(page):
        page_title = normalize_title(page.get("title", ""))
        description = clean(page.get("description", "")).lower()

        score = 0

        if page_title == target:
            score += 100
        elif target in page_title or page_title in target:
            score += 50

        if "film" in description or "movie" in description:
            score += 20

        if target_year and target_year in clean(page.get("excerpt", "")):
            score += 5

        return score

    candidates = sorted(candidates, key=candidate_score, reverse=True)
    return candidates[0] if candidates else None


def get_summary(page_title):
    url = SUMMARY_BASE + quote(page_title.replace(" ", "_"), safe="()_-'")

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code == 404:
            return None

        response.raise_for_status()
        return response.json()

    except Exception as exc:
        return {"error": str(exc)}


def enrich_movie(title, year):
    page = search_wikipedia(title, year)

    if isinstance(page, dict) and "error" in page:
        return {
            "wiki_title": "",
            "wiki_url": "",
            "wiki_summary": "",
            "wiki_description": "",
            "wiki_thumbnail": "",
            "wikidata_id": "",
            "status": "error",
            "error": page["error"],
        }

    if not page:
        return {
            "wiki_title": "",
            "wiki_url": "",
            "wiki_summary": "",
            "wiki_description": "",
            "wiki_thumbnail": "",
            "wikidata_id": "",
            "status": "not_found",
            "error": "",
        }

    wiki_title = clean(page.get("title", ""))
    summary = get_summary(wiki_title)

    if isinstance(summary, dict) and "error" in summary:
        return {
            "wiki_title": wiki_title,
            "wiki_url": "",
            "wiki_summary": "",
            "wiki_description": clean(page.get("description", "")),
            "wiki_thumbnail": "",
            "wikidata_id": clean(page.get("wikibase_item", "")),
            "status": "summary_error",
            "error": summary["error"],
        }

    if not summary:
        return {
            "wiki_title": wiki_title,
            "wiki_url": "",
            "wiki_summary": "",
            "wiki_description": clean(page.get("description", "")),
            "wiki_thumbnail": "",
            "wikidata_id": clean(page.get("wikibase_item", "")),
            "status": "search_only",
            "error": "",
        }

    content_urls = summary.get("content_urls", {})
    desktop = content_urls.get("desktop", {})

    return {
        "wiki_title": wiki_title,
        "wiki_url": clean(desktop.get("page", "")),
        "wiki_summary": clean(summary.get("extract", "")),
        "wiki_description": clean(
            summary.get("description", "")
            or page.get("description", "")
        ),
        "wiki_thumbnail": clean(
            (summary.get("thumbnail") or {}).get("source", "")
        ),
        "wikidata_id": clean(
            summary.get("wikibase_item", "")
            or page.get("wikibase_item", "")
        ),
        "status": "matched",
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of currently unenriched movies to process.",
    )
    args = parser.parse_args()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    metadata = pd.read_csv(INPUT_PATH, low_memory=False)
    cache = load_cache()

    # Add columns if they don't already exist.
    columns = [
        "wiki_title",
        "wiki_url",
        "wiki_summary",
        "wiki_description",
        "wiki_thumbnail",
        "wikidata_id",
        "wiki_status",
        "wiki_error",
    ]

    for column in columns:
        if column not in metadata.columns:
            metadata[column] = ""

    pending = []

    for idx, row in metadata.iterrows():
        title = clean(row.get("title", ""))
        year = clean(row.get("year", ""))

        key = f"{title}|{year}"

        if key in cache:
            result = cache[key]
            for column in columns:
                metadata.at[idx, column] = result.get(
                    column,
                    result.get(
                        column.replace("wiki_status", "status"),
                        "",
                    ),
                )
            continue

        pending.append((idx, key, title, year))

    if args.limit is not None:
        pending = pending[: max(args.limit, 0)]

    print("=" * 60)
    print("DeepMovie Wikipedia enrichment")
    print("=" * 60)
    print(f"Movies in dataset : {len(metadata):,}")
    print(f"Already cached    : {len(cache):,}")
    print(f"To process now    : {len(pending):,}")
    print()

    matched = 0
    not_found = 0
    errors = 0

    for count, (idx, key, title, year) in enumerate(pending, start=1):

        print(
            f"[{count}/{len(pending)}] "
            f"{title} ({year})",
            flush=True,
        )

        result = enrich_movie(title, year)

        # Convert result keys to dataframe column names.
        cache_result = {
            "wiki_title": result.get("wiki_title", ""),
            "wiki_url": result.get("wiki_url", ""),
            "wiki_summary": result.get("wiki_summary", ""),
            "wiki_description": result.get("wiki_description", ""),
            "wiki_thumbnail": result.get("wiki_thumbnail", ""),
            "wikidata_id": result.get("wikidata_id", ""),
            "status": result.get("status", ""),
            "error": result.get("error", ""),
        }

        cache[key] = cache_result

        metadata.at[idx, "wiki_title"] = cache_result["wiki_title"]
        metadata.at[idx, "wiki_url"] = cache_result["wiki_url"]
        metadata.at[idx, "wiki_summary"] = cache_result["wiki_summary"]
        metadata.at[idx, "wiki_description"] = cache_result["wiki_description"]
        metadata.at[idx, "wiki_thumbnail"] = cache_result["wiki_thumbnail"]
        metadata.at[idx, "wikidata_id"] = cache_result["wikidata_id"]
        metadata.at[idx, "wiki_status"] = cache_result["status"]
        metadata.at[idx, "wiki_error"] = cache_result["error"]

        status = cache_result["status"]

        if status == "matched":
            matched += 1
            print(f"    ✓ matched: {cache_result['wiki_title']}")
        elif status == "not_found":
            not_found += 1
            print("    - no Wikipedia match")
        else:
            errors += 1
            print(f"    ! {status}")

        # Save frequently so the process can be stopped/resumed safely.
        if count % 10 == 0:
            save_cache(cache)
            metadata.to_csv(
                OUTPUT_PATH,
                index=False,
                encoding="utf-8-sig",
            )

        time.sleep(SLEEP_SECONDS)

    save_cache(cache)
    metadata.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 60)
    print("ENRICHMENT COMPLETE")
    print("=" * 60)
    print(f"Matched this run : {matched}")
    print(f"Not found        : {not_found}")
    print(f"Other/errors     : {errors}")
    print(f"Output           : {OUTPUT_PATH}")
    print(f"Cache            : {CACHE_PATH}")
    print()
    print(
        "IMPORTANT: movie_embeddings.npy and movie_faiss.index "
        "were not modified."
    )


if __name__ == "__main__":
    main()
