import pandas as pd

TIMDB = r"data\timdb\TIMDB\1950-2019\bollywood_full.csv"
INDIAN = r"data\indian_50k\indian movies.csv"

OUTPUT = r"data\indian_movies_merged.csv"


print("Loading datasets...")

timdb = pd.read_csv(TIMDB, low_memory=False)
indian = pd.read_csv(INDIAN, low_memory=False)

print(f"TIMDB rows: {len(timdb)}")
print(f"Indian Movies rows: {len(indian)}")


# ---------------------------------------------------------
# 1. Normalize IMDb IDs
# ---------------------------------------------------------

timdb["imdb_id"] = timdb["imdb_id"].astype(str).str.strip()
indian["imdb_id"] = indian["ID"].astype(str).str.strip()


# ---------------------------------------------------------
# 2. Rename Dataset B columns
# ---------------------------------------------------------

indian = indian.rename(columns={
    "Movie Name": "indian_title",
    "Year": "indian_year",
    "Timing(min)": "indian_runtime",
    "Rating(10)": "indian_rating",
    "Votes": "indian_votes",
    "Genre": "indian_genre",
    "Language": "language"
})


# ---------------------------------------------------------
# 3. Keep useful columns
# ---------------------------------------------------------

timdb_clean = timdb[
    [
        "imdb_id",
        "title_x",
        "original_title",
        "year_of_release",
        "runtime",
        "genres",
        "imdb_rating",
        "imdb_votes",
        "story",
        "summary",
        "tagline",
        "actors",
        "wiki_link",
        "poster_path"
    ]
].copy()


indian_clean = indian[
    [
        "imdb_id",
        "indian_title",
        "indian_year",
        "indian_runtime",
        "indian_rating",
        "indian_votes",
        "indian_genre",
        "language"
    ]
].copy()


# ---------------------------------------------------------
# 4. Merge using IMDb ID
# ---------------------------------------------------------

merged = indian_clean.merge(
    timdb_clean,
    on="imdb_id",
    how="left"
)


# ---------------------------------------------------------
# 5. Create unified fields
# ---------------------------------------------------------

merged["title"] = (
    merged["indian_title"]
    .fillna(merged["title_x"])
)

merged["year"] = (
    merged["indian_year"]
    .fillna(merged["year_of_release"])
)

merged["genre"] = (
    merged["indian_genre"]
    .replace("-", pd.NA)
    .fillna(merged["genres"])
)

merged["rating"] = (
    merged["indian_rating"]
    .replace("-", pd.NA)
)

merged["runtime_minutes"] = (
    merged["indian_runtime"]
    .str.extract(r"(\d+)", expand=False)
)

merged["story"] = merged["story"].fillna("")
merged["summary"] = merged["summary"].fillna("")
merged["actors"] = merged["actors"].fillna("")
merged["tagline"] = merged["tagline"].fillna("")


# ---------------------------------------------------------
# 6. Calculate TIMDB match coverage
# ---------------------------------------------------------

matched = merged["title_x"].notna().sum()
total = len(merged)

print("\n" + "=" * 70)
print("MERGE RESULTS")
print("=" * 70)

print(f"Total Indian movie rows: {total}")
print(f"Matched with TIMDB:      {matched}")
print(f"Unmatched:               {total - matched}")
print(f"Match percentage:        {matched / total * 100:.2f}%")


# ---------------------------------------------------------
# 7. Save
# ---------------------------------------------------------

merged.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:")
print(OUTPUT)

print("\nFinal shape:")
print(merged.shape)

print("\nLanguages:")
print(
    merged["language"]
    .value_counts()
    .head(20)
    .to_string()
)

print("\nSample:")
print(
    merged[
        [
            "imdb_id",
            "title",
            "year",
            "language",
            "genre",
            "story"
        ]
    ]
    .head(10)
    .to_string()
)