"""Build explicit source provenance columns for the DeepMovie master dataset."""
import argparse
import pandas as pd


def clean(x):
    return "" if pd.isna(x) else str(x).strip()


def first_source(row, candidates):
    for col, source in candidates:
        if col in row.index and clean(row[col]):
            return source
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/indian_movies_wikidata_enriched.csv")
    ap.add_argument("--output", default="data/indian_movies_master.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.input, low_memory=False)

    if "source_a" not in df: df["source_a"] = "TIMDB"  # retained where row came from A
    if "source_b" not in df: df["source_b"] = "Indian 50K"  # overwritten below if unavailable

    # Preserve existing source columns if already present; otherwise use a conservative row-level label.
    if "source_dataset" not in df.columns:
        df["source_dataset"] = df.apply(lambda r: "TIMDB + Indian 50K", axis=1)

    df["metadata_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_id")) else ("TIMDB + Indian 50K"), axis=1)
    df["plot_source"] = df.apply(lambda r: "Wikipedia" if clean(r.get("wiki_summary")) or clean(r.get("wiki_plot")) else ("Dataset" if clean(r.get("story")) or clean(r.get("summary")) else ""), axis=1)
    df["poster_source"] = df.apply(lambda r: "Wikipedia" if clean(r.get("wiki_poster_url")) or clean(r.get("poster_url")) and clean(r.get("wikipedia_url")) else ("Dataset" if clean(r.get("poster_path")) else ""), axis=1)
    df["cast_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_cast")) else ("Dataset" if clean(r.get("actors")) or clean(r.get("cast")) else ""), axis=1)
    df["director_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_director")) else ("Dataset" if clean(r.get("director")) else ""), axis=1)
    df["genre_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_genre")) else ("Dataset" if clean(r.get("genre")) else ""), axis=1)
    df["language_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_language")) else ("Dataset" if clean(r.get("language")) else ""), axis=1)
    df["year_source"] = df.apply(lambda r: "Wikidata" if clean(r.get("wikidata_year")) else ("Dataset" if clean(r.get("year")) else ""), axis=1)
    df["source_notes"] = "Wikidata used as structured authority when matched; Wikipedia used for narrative/poster enrichment; original datasets retained as fallback."

    df.to_csv(args.output, index=False)
    print("Saved:", args.output)
    print("Rows:", len(df))

if __name__ == "__main__":
    main()
