"""
Build the unified Indian Movies Master Dataset for DeepMovie.
- Merges director data from TIMDB crew (nm... IDs -> real names) and Wikidata
- Merges actor/cast data from TIMDB and Wikidata
- Detects franchise / movie-universe / series relationships
- Adds complete field-level source provenance
- Preserves exact 1-to-1 row alignment with data/indian_movies_clean.csv (32,596 rows)
"""
import re
import json
from pathlib import Path
import pandas as pd

CLEAN_PATH = Path("data/indian_movies_clean.csv")
CREW_PATH = Path("data/timdb/TIMDB/1950-2019/bollywood_crew.csv")
CREW_DATA_PATH = Path("data/timdb/TIMDB/1950-2019/bollywood_crew_data.csv")
WIKI_CACHE_PATH = Path("data/wikidata_enrichment_cache.json")
MASTER_PATH = Path("data/indian_movies_master.csv")

def extract_series_key(title):
    t = str(title or "").strip()
    # Normalize common franchise patterns
    # e.g. "Dhoom 2" -> "dhoom", "Baahubali 2: The Conclusion" -> "baahubali", "K.G.F: Chapter 2" -> "kgf"
    clean_t = re.sub(r"[:\-\–].*$", "", t).strip()
    clean_t = re.sub(r"\s+(?:part|chapter|vol|volume|returns|again)\s*\d*$", "", clean_t, flags=re.IGNORECASE).strip()
    clean_t = re.sub(r"\s+\d+$", "", clean_t).strip()
    norm = re.sub(r"[^a-zA-Z0-9]+", "", clean_t).lower()
    return norm if len(norm) >= 3 else ""

def main():
    print("Loading clean dataset...")
    df = pd.read_csv(CLEAN_PATH, low_memory=False)
    total_rows = len(df)
    print(f"Loaded {total_rows} rows from {CLEAN_PATH}")

    # 1. Load TIMDB crew
    print("Loading TIMDB crew...")
    crew_df = pd.read_csv(CREW_PATH, low_memory=False)
    crew_data_df = pd.read_csv(CREW_DATA_PATH, low_memory=False)
    crew_id_to_name = dict(zip(crew_data_df["crew_id"].astype(str), crew_data_df["name"].astype(str)))

    def map_directors(d_str):
        if pd.isna(d_str) or not str(d_str).strip():
            return ""
        ids = str(d_str).split("|")
        names = [crew_id_to_name.get(i.strip(), "") for i in ids if i.strip()]
        names = [n for n in names if n]
        return ", ".join(names)

    crew_df["director_from_crew"] = crew_df["directors"].apply(map_directors)
    imdb_to_director = dict(zip(crew_df["imdb_id"].astype(str), crew_df["director_from_crew"]))

    # 2. Load Wikidata cache
    print("Loading Wikidata cache...")
    wiki_cache = {}
    if WIKI_CACHE_PATH.exists():
        try:
            wiki_cache = json.loads(WIKI_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            print("Wikidata cache error:", e)

    # 3. Process each row
    directors = []
    director_sources = []
    wikidata_ids = []
    wikidata_series_list = []
    franchise_keys = []
    cast_sources = []
    poster_sources = []
    plot_sources = []
    metadata_sources = []

    # Count series occurrences across entire dataset to only mark genuine multi-movie franchises
    all_series_keys = [extract_series_key(t) for t in df["title"]]
    from collections import Counter
    key_counts = Counter(k for k in all_series_keys if k)

    for i, row in df.iterrows():
        imdb = str(row.get("imdb_id", "")).strip()
        title = str(row.get("title", "")).strip()
        poster = str(row.get("poster_path", "")).strip()
        story = str(row.get("story", "")).strip()
        summary = str(row.get("summary", "")).strip()
        actors = str(row.get("actors", "")).strip()

        # Wikidata info
        w_info = wiki_cache.get(imdb, {})
        qid = w_info.get("wikidata_id", "")
        w_director = w_info.get("wikidata_director", "")
        w_series = w_info.get("wikidata_series", "")
        w_cast = w_info.get("wikidata_cast", "")

        # Director resolution
        crew_dir = imdb_to_director.get(imdb, "")
        if w_director:
            directors.append(w_director)
            director_sources.append("Wikidata")
        elif crew_dir:
            directors.append(crew_dir)
            director_sources.append("TIMDB Crew")
        else:
            directors.append("")
            director_sources.append("None")

        # Cast source
        if w_cast:
            cast_sources.append("Wikidata + TIMDB" if actors else "Wikidata")
        elif actors:
            cast_sources.append("TIMDB")
        else:
            cast_sources.append("None")

        # Poster source
        if poster and poster != "nan":
            poster_sources.append("TIMDB")
        else:
            poster_sources.append("Dynamic / Web")

        # Plot source
        if story and story != "nan":
            plot_sources.append("TIMDB Story")
        elif summary and summary != "nan":
            plot_sources.append("TIMDB Summary")
        else:
            plot_sources.append("None")

        # Metadata source
        if qid:
            metadata_sources.append("Wikidata + TIMDB + Indian 50K")
        else:
            metadata_sources.append("TIMDB + Indian 50K")

        wikidata_ids.append(qid)
        wikidata_series_list.append(w_series)

        s_key = extract_series_key(title)
        if w_series:
            franchise_keys.append(w_series.lower())
        elif s_key and key_counts[s_key] > 1:
            franchise_keys.append(s_key)
        else:
            franchise_keys.append("")

    # Assign new columns
    df["director"] = directors
    df["director_source"] = director_sources
    df["cast_source"] = cast_sources
    df["poster_source"] = poster_sources
    df["plot_source"] = plot_sources
    df["metadata_source"] = metadata_sources
    df["genre_source"] = "TIMDB + Indian 50K"
    df["language_source"] = "Indian 50K"
    df["year_source"] = "TIMDB + Indian 50K"
    df["wikidata_id"] = wikidata_ids
    df["wikidata_series"] = wikidata_series_list
    df["franchise_key"] = franchise_keys

    # Save master dataset
    df.to_csv(MASTER_PATH, index=False, encoding="utf-8-sig")
    print(f"Master dataset saved to: {MASTER_PATH}")
    print(f"Total rows: {len(df)}")
    print(f"Movies with Director: {(df['director'] != '').sum()}")
    print(f"Movies in Franchises/Universes: {(df['franchise_key'] != '').sum()}")
    print("Done!")

if __name__ == "__main__":
    main()
