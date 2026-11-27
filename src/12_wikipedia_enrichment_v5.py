"""
DeepMovie - Wikipedia + Poster Enrichment v5

v5 adds a small, explicit alias map for known Indian-film Wikipedia titles
that are hard to resolve automatically. It also uses MediaWiki's
PageImages property to retrieve the page's selected image when the normal
page thumbnail/original fields are absent.

Run:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment_v5.py --test_titles

Then, if the test is good:
    .\.venv\Scripts\python.exe src\12_wikipedia_enrichment_v5.py --limit 50

No embeddings or FAISS files are modified.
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
OUTPUT_PATH = ROOT / "data" / "indian_movies_wiki_enriched_v5.csv"
CACHE_PATH = ROOT / "data" / "wiki_enrichment_cache_v5.json"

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

# Explicit aliases for known difficult/ambiguous Indian-film titles.
# These are only used as candidate page names; the normal validation still
# checks title/year/film identity before accepting them.
KNOWN_WIKI_ALIASES = {
    "ramudu bheemudu": [
        ("en", "Ramudu Bheemudu (1988 film)"),
    ],
    "rogue": [
        ("en", "Rogue (2017 film)"),
    ],
    "sikandar": [
        ("en", "Sikandar (1976 film)"),
    ],
    "coffee bloom": [
        ("en", "Coffee Bloom"),
    ],
    "vidiyum munn": [
        ("en", "Vidiyum Munn"),
    ],
    "olappeeppi": [
        ("en", "Olapeeppi"),
    ],
    "olapeeppi": [
        ("en", "Olapeeppi"),
    ],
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


def existing_poster(row):
    for col in [
        "poster_url",
        "poster_path",
        "Poster_Link",
        "poster",
    ]:
        if col in row.index:
            value = clean_text(row.get(col))

            if value and value.lower() not in {
                "nan",
                "none",
                "null",
            }:
                return value

    return ""


def api_page(title, lang_code):
    url = f"https://{lang_code}.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "titles": title,
        "prop": "pageimages|extracts|info|pageprops",
        "piprop": "thumbnail|original",
        "pithumbsize": "1000",
        "exintro": "1",
        "explaintext": "1",
        "inprop": "url",
    }

    try:
        response = session.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code != 200:
            return None

        pages = response.json().get(
            "query", {}
        ).get("pages", [])

        if not pages:
            return None

        page = pages[0]

        if page.get("missing"):
            return None

        return {
            "title": clean_text(page.get("title")),
            "description": "",
            "extract": clean_text(page.get("extract")),
            "thumbnail": clean_text(
                (page.get("thumbnail") or {}).get("source")
            ),
            "originalimage": clean_text(
                (page.get("original") or {}).get("source")
            ),
            "wikibase_item": clean_text(
                (page.get("pageprops") or {}).get(
                    "wikibase_item"
                )
            ),
            "wiki_url": clean_text(
                page.get("fullurl")
            ),
            "source": "action_api",
            "lang_code": lang_code,
        }

    except (
        requests.RequestException,
        ValueError,
        KeyError,
    ):
        return None


def page_image(title, lang_code):
    """
    Dedicated PageImages call.

    MediaWiki PageImages exposes the selected page thumbnail and/or original
    image through prop=pageimages.
    """
    url = f"https://{lang_code}.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "titles": title,
        "prop": "pageimages",
        "piprop": "thumbnail|original",
        "pithumbsize": "1000",
    }

    try:
        response = session.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code != 200:
            return {}

        pages = response.json().get(
            "query", {}
        ).get("pages", [])

        if not pages:
            return {}

        page = pages[0]

        return {
            "thumbnail": clean_text(
                (page.get("thumbnail") or {}).get(
                    "source"
                )
            ),
            "originalimage": clean_text(
                (page.get("original") or {}).get(
                    "source"
                )
            ),
            "pageimage": clean_text(
                page.get("pageimage")
            ),
        }

    except (
        requests.RequestException,
        ValueError,
    ):
        return {}


def rest_summary(title, lang_code):
    url = (
        f"https://{lang_code}.wikipedia.org/"
        f"api/rest_v1/page/summary/"
        f"{quote(title.replace(' ', '_'))}"
    )

    try:
        response = session.get(
            url,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code != 200:
            return None

        data = response.json()

        return {
            "title": clean_text(
                data.get("title")
            ) or title,
            "description": clean_text(
                data.get("description")
            ),
            "extract": clean_text(
                data.get("extract")
            ),
            "thumbnail": clean_text(
                (data.get("thumbnail") or {}).get(
                    "source"
                )
            ),
            "originalimage": clean_text(
                (data.get("originalimage") or {}).get(
                    "source"
                )
            ),
            "wikibase_item": clean_text(
                data.get("wikibase_item")
            ),
            "wiki_url": clean_text(
                (data.get("content_urls") or {})
                .get("desktop", {})
                .get("page")
            ),
            "source": "rest",
            "lang_code": lang_code,
        }

    except (
        requests.RequestException,
        ValueError,
    ):
        return None


def rest_search(query, lang_code):
    url = (
        f"https://{lang_code}.wikipedia.org/"
        "w/rest.php/v1/search/page"
    )

    try:
        response = session.get(
            url,
            params={
                "q": query,
                "limit": 10,
            },
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code != 200:
            return []

        return response.json().get(
            "pages", []
        ) or []

    except (
        requests.RequestException,
        ValueError,
    ):
        return []


def wikidata_entity(qid):
    if not qid:
        return None

    url = "https://www.wikidata.org/w/api.php"

    params = {
        "action": "wbgetentities",
        "ids": qid,
        "format": "json",
        "props": "claims|descriptions",
        "languages": "en",
    }

    try:
        response = session.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code != 200:
            return None

        return response.json().get(
            "entities", {}
        ).get(qid)

    except (
        requests.RequestException,
        ValueError,
    ):
        return None


def wikidata_years(entity):
    years = []

    if not entity:
        return years

    for claim in entity.get(
        "claims", {}
    ).get("P577", []):

        try:
            value = (
                claim["mainsnak"]
                ["datavalue"]
                ["value"]
                ["time"]
            )

            match = re.search(
                r"([12]\d{3})",
                value,
            )

            if match:
                years.append(
                    int(match.group(1))
                )

        except (
            KeyError,
            TypeError,
            AttributeError,
        ):
            pass

    return years


def is_film(entity, text):
    description = ""

    if entity:
        description = clean_text(
            entity.get("descriptions", {})
            .get("en", {})
            .get("value", "")
        )

    combined = (
        f"{description} {text}"
    ).lower()

    return any(
        word in combined
        for word in [
            "film",
            "movie",
            "television film",
            "short film",
            "indian film",
        ]
    )


def query_variants(title, year):
    values = [
        title,
        f"{title} (film)",
    ]

    if year:
        values.extend(
            [
                f"{title} ({year} film)",
                f"{title} ({year})",
            ]
        )

    values.append(
        f"{title} film"
    )

    output = []
    seen = set()

    for value in values:
        value = clean_text(value)

        if value and value not in seen:
            output.append(value)
            seen.add(value)

    return output


def candidate_from_search(
    page,
    lang_code,
):
    return {
        "title": clean_text(
            page.get("title")
            or page.get("key")
        ),
        "description": clean_text(
            page.get("description")
        ),
        "extract": clean_text(
            page.get("excerpt")
        ),
        "thumbnail": clean_text(
            (page.get("thumbnail") or {}).get(
                "url"
            )
        ),
        "originalimage": "",
        "wikibase_item": clean_text(
            page.get("wikibase_item")
        ),
        "wiki_url": "",
        "source": "search",
        "lang_code": lang_code,
    }


def score_candidate(
    movie_title,
    movie_year,
    movie_language,
    candidate,
):
    page_title = candidate["title"]

    score = (
        0.68
        * title_similarity(
            movie_title,
            page_title,
        )
    )

    if normalize_title(
        movie_title
    ) == normalize_title(
        page_title
    ):
        score += 0.22

    text = (
        clean_text(
            candidate.get(
                "description"
            )
        )
        + " "
        + clean_text(
            candidate.get(
                "extract"
            )
        )
    ).lower()

    if (
        "film" in text
        or "movie" in text
    ):
        score += 0.06

    if movie_year:
        years = {
            int(x)
            for x in re.findall(
                r"\b(18\d{2}|19\d{2}|20\d{2}|21\d{2})\b",
                text,
            )
        }

        if movie_year in years:
            score += 0.14

    native = LANG_WIKI.get(
        movie_language
    )

    if (
        native
        and candidate["lang_code"]
        == native
    ):
        score += 0.04

    return score


def enrich_movie(row):
    title = clean_text(
        row.get("title")
    )

    language = clean_text(
        row.get("language")
    ).lower()

    year = year_value(
        row.get("year")
    )

    fallback_poster = existing_poster(
        row
    )

    if not title:
        return {
            "wiki_status": "no_title",
            "wiki_error": "missing title",
            "poster_url": fallback_poster,
        }

    native = LANG_WIKI.get(
        language
    )

    languages = []

    if native:
        languages.append(native)

    if "en" not in languages:
        languages.append("en")

    candidates = {}

    # -----------------------------------------------------
    # A. KNOWN ALIASES FIRST
    # -----------------------------------------------------
    alias_key = normalize_title(
        title
    )

    for lang, alias in (
        KNOWN_WIKI_ALIASES.get(
            alias_key,
            [],
        )
    ):
        result = api_page(
            alias,
            lang,
        )

        time.sleep(
            SLEEP_SECONDS
        )

        if result:
            key = (
                lang,
                normalize_title(
                    result["title"]
                ),
            )

            # Mark this as an alias-assisted candidate.
            result["alias_match"] = True
            candidates[key] = result

    # -----------------------------------------------------
    # B. EXACT TITLE LOOKUP
    # -----------------------------------------------------
    for lang in languages:
        for query in query_variants(
            title,
            year,
        ):
            result = api_page(
                query,
                lang,
            )

            time.sleep(
                SLEEP_SECONDS
            )

            if not result:
                continue

            key = (
                lang,
                normalize_title(
                    result["title"]
                ),
            )

            candidates[key] = result

    # -----------------------------------------------------
    # C. REST SUMMARY FALLBACK
    # -----------------------------------------------------
    if not candidates:
        for lang in languages:
            for query in query_variants(
                title,
                year,
            ):
                result = rest_summary(
                    query,
                    lang,
                )

                time.sleep(
                    SLEEP_SECONDS
                )

                if result:
                    key = (
                        lang,
                        normalize_title(
                            result["title"]
                        ),
                    )

                    candidates[key] = result

    # -----------------------------------------------------
    # D. SEARCH FALLBACK
    # -----------------------------------------------------
    if not candidates:
        for lang in languages:
            for query in query_variants(
                title,
                year,
            ):
                pages = rest_search(
                    query,
                    lang,
                )

                time.sleep(
                    SLEEP_SECONDS
                )

                for page in pages:
                    candidate = (
                        candidate_from_search(
                            page,
                            lang,
                        )
                    )

                    if not candidate[
                        "title"
                    ]:
                        continue

                    key = (
                        lang,
                        normalize_title(
                            candidate[
                                "title"
                            ]
                        ),
                    )

                    candidates[key] = (
                        candidate
                    )

    if not candidates:
        return {
            "wiki_status": "not_found",
            "wiki_error": (
                "no direct/search result"
            ),
            "poster_url": fallback_poster,
        }

    # -----------------------------------------------------
    # E. SCORE + WIKIDATA
    # -----------------------------------------------------
    scored = []

    for candidate in candidates.values():

        score = score_candidate(
            title,
            year,
            language,
            candidate,
        )

        # Alias candidates are already manually tied to a
        # known page name, but they still need film/year checks.
        if candidate.get(
            "alias_match"
        ):
            score += 0.15

        qid = clean_text(
            candidate.get(
                "wikibase_item"
            )
        )

        entity = None
        qyears = []

        if qid:
            entity = wikidata_entity(
                qid
            )

            time.sleep(
                SLEEP_SECONDS
            )

            qyears = wikidata_years(
                entity
            )

            if (
                year
                and year in qyears
            ):
                score += 0.20

        candidate[
            "score"
        ] = score

        candidate[
            "wikidata_years"
        ] = qyears

        candidate[
            "is_film"
        ] = is_film(
            entity,
            candidate.get(
                "extract",
                "",
            ),
        )

        scored.append(
            candidate
        )

    scored.sort(
        key=lambda item:
        item["score"],
        reverse=True,
    )

    best = scored[0]

    # -----------------------------------------------------
    # F. CONFIDENCE
    # -----------------------------------------------------
    if (
        best["score"]
        < CONFIDENCE_THRESHOLD
    ):
        return {
            "wiki_status":
                "low_confidence",
            "wiki_error": (
                f"best={best['title']} "
                f"score={best['score']:.3f}"
            ),
            "wiki_match_score":
                round(
                    best["score"],
                    4,
                ),
            "poster_url":
                fallback_poster,
        }

    text = (
        clean_text(
            best.get(
                "description"
            )
        )
        + " "
        + clean_text(
            best.get(
                "extract"
            )
        )
    ).lower()

    if (
        not best["is_film"]
        and "film" not in text
        and "movie" not in text
    ):
        return {
            "wiki_status":
                "low_confidence",
            "wiki_error": (
                f"not clearly a film page: "
                f"{best['title']} "
                f"score={best['score']:.3f}"
            ),
            "wiki_match_score":
                round(
                    best["score"],
                    4,
                ),
            "poster_url":
                fallback_poster,
        }

    # -----------------------------------------------------
    # G. FINAL PAGE IMAGE LOOKUP
    # -----------------------------------------------------
    wiki_title = best[
        "title"
    ]

    lang = best[
        "lang_code"
    ]

    final_page = api_page(
        wiki_title,
        lang,
    )

    time.sleep(
        SLEEP_SECONDS
    )

    if final_page:
        for key, value in (
            final_page.items()
        ):
            if value:
                best[key] = value

    # Dedicated PageImages fallback.
    image_data = page_image(
        wiki_title,
        lang,
    )

    time.sleep(
        SLEEP_SECONDS
    )

    if image_data.get(
        "thumbnail"
    ) and not best.get(
        "thumbnail"
    ):
        best["thumbnail"] = (
            image_data[
                "thumbnail"
            ]
        )

    if image_data.get(
        "originalimage"
    ) and not best.get(
        "originalimage"
    ):
        best[
            "originalimage"
        ] = image_data[
            "originalimage"
        ]

    poster = (
        clean_text(
            best.get(
                "originalimage"
            )
        )
        or clean_text(
            best.get(
                "thumbnail"
            )
        )
        or fallback_poster
    )

    wiki_url = clean_text(
        best.get(
            "wiki_url"
        )
    )

    if not wiki_url:
        wiki_url = (
            f"https://{lang}.wikipedia.org/wiki/"
            f"{quote(wiki_title.replace(' ', '_'))}"
        )

    return {
        "wiki_title":
            wiki_title,
        "wiki_url":
            wiki_url,
        "wiki_summary":
            clean_text(
                best.get(
                    "extract"
                )
            ),
        "wiki_description":
            clean_text(
                best.get(
                    "description"
                )
            ),
        "wiki_thumbnail":
            clean_text(
                best.get(
                    "thumbnail"
                )
            ),
        "poster_url":
            poster,
        "wikidata_id":
            clean_text(
                best.get(
                    "wikibase_item"
                )
            ),
        "wiki_language":
            lang,
        "wiki_match_score":
            round(
                best["score"],
                4,
            ),
        "wiki_status":
            "matched",
        "wiki_error":
            "",
    }


def test_titles(df):
    titles = [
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
    print(
        "DeepMovie v5 Wikipedia + poster test"
    )
    print("=" * 60)

    for title in titles:

        matches = df[
            df["title"]
            .astype(str)
            .str.strip()
            .str.lower()
            == title.lower()
        ]

        if len(matches) == 0:
            print(
                f"\n{title}: "
                "NOT IN DATASET"
            )
            continue

        row = matches.iloc[0]

        print(
            f"\n{title} | "
            f"year={clean_text(row.get('year'))} | "
            f"language={clean_text(row.get('language'))}"
        )

        result = enrich_movie(
            row
        )

        print(
            f"  status : "
            f"{result.get('wiki_status')}"
        )

        if (
            result.get(
                "wiki_status"
            )
            == "matched"
        ):
            print(
                f"  wiki   : "
                f"{result.get('wiki_title')}"
            )
            print(
                f"  score  : "
                f"{result.get('wiki_match_score')}"
            )
            print(
                f"  poster : "
                f"{'YES' if result.get('poster_url') else 'NO'}"
            )
            print(
                f"  url    : "
                f"{result.get('wiki_url')}"
            )
        else:
            print(
                f"  detail : "
                f"{result.get('wiki_error')}"
            )

    print(
        "\n" + "=" * 60
    )
    print("TEST COMPLETE")
    print("=" * 60)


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
        return json.loads(
            CACHE_PATH.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return {}


def save_cache(cache):
    CACHE_PATH.write_text(
        json.dumps(
            cache,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--test_titles",
        action="store_true",
    )

    args = parser.parse_args()

    df = pd.read_csv(
        INPUT_PATH
    )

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

    uncached = [
        idx
        for idx, row
        in output.iterrows()
        if cache_key(row)
        not in cache
    ]

    if args.limit is not None:
        uncached = uncached[
            :args.limit
        ]

    print("=" * 60)
    print(
        "DeepMovie Wikipedia + Poster "
        "enrichment v5"
    )
    print("=" * 60)
    print(
        f"Movies in dataset : "
        f"{len(output):,}"
    )
    print(
        f"Already cached    : "
        f"{len(cache):,}"
    )
    print(
        f"To process now    : "
        f"{len(uncached):,}"
    )
    print()

    matched = 0
    low_conf = 0
    not_found = 0
    errors = 0

    for n, idx in enumerate(
        uncached,
        1,
    ):

        row = output.loc[idx]

        print(
            f"[{n}/{len(uncached)}] "
            f"{clean_text(row.get('title'))} "
            f"({clean_text(row.get('year'))})"
        )

        try:
            result = enrich_movie(
                row
            )

            cache[
                cache_key(row)
            ] = result

            for col, value in (
                result.items()
            ):
                output.at[
                    idx,
                    col,
                ] = value

            status = result.get(
                "wiki_status"
            )

            if status == "matched":
                matched += 1

                print(
                    f"    ✓ matched: "
                    f"{result.get('wiki_title')} "
                    f"| score={result.get('wiki_match_score')}"
                )

                print(
                    f"    🖼 poster: "
                    f"{'yes' if result.get('poster_url') else 'no'}"
                )

            elif (
                status
                == "low_confidence"
            ):
                low_conf += 1

                print(
                    f"    ? "
                    f"{result.get('wiki_error')}"
                )

            elif status == "not_found":
                not_found += 1

                print(
                    "    - no suitable "
                    "Wikipedia page"
                )

            else:
                errors += 1

                print(
                    f"    ! "
                    f"{result.get('wiki_error')}"
                )

        except Exception as exc:
            errors += 1

            result = {
                "wiki_status":
                    "error",
                "wiki_error":
                    str(exc),
                "poster_url":
                    existing_poster(
                        row
                    ),
            }

            cache[
                cache_key(row)
            ] = result

            for col, value in (
                result.items()
            ):
                output.at[
                    idx,
                    col,
                ] = value

            print(
                f"    ! error: {exc}"
            )

        if n % 10 == 0:
            save_cache(cache)

            output.to_csv(
                OUTPUT_PATH,
                index=False,
                encoding="utf-8-sig",
            )

            print(
                "    [checkpoint saved]"
            )

    save_cache(cache)

    output.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 60)
    print("ENRICHMENT COMPLETE")
    print("=" * 60)
    print(
        f"Matched this run : "
        f"{matched}"
    )
    print(
        f"Low confidence   : "
        f"{low_conf}"
    )
    print(
        f"Not found        : "
        f"{not_found}"
    )
    print(
        f"Errors           : "
        f"{errors}"
    )
    print(
        f"Output           : "
        f"{OUTPUT_PATH}"
    )
    print(
        f"Cache            : "
        f"{CACHE_PATH}"
    )
    print()
    print(
        "IMPORTANT: "
        "movie_embeddings.npy and "
        "movie_faiss.index were not modified."
    )


if __name__ == "__main__":
    main()
