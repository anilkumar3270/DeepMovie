import pandas as pd
import re

INPUT = r"data\indian_movies_merged.csv"
OUTPUT = r"data\indian_movies_clean.csv"

TARGET_LANGUAGES = {
    "hindi",
    "telugu",
    "tamil",
    "malayalam",
    "kannada"
}


print("Loading merged dataset...")
df = pd.read_csv(INPUT, low_memory=False)

print(f"Original rows: {len(df)}")


# ---------------------------------------------------------
# 1. Keep only target Indian languages
# ---------------------------------------------------------

df["language"] = (
    df["language"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[df["language"].isin(TARGET_LANGUAGES)].copy()

print(f"Rows after language filtering: {len(df)}")


# ---------------------------------------------------------
# 2. Remove rows without a usable title
# ---------------------------------------------------------

df["title"] = df["title"].astype(str).str.strip()

df = df[
    df["title"].notna() &
    (df["title"] != "") &
    (df["title"] != "nan")
].copy()


# ---------------------------------------------------------
# 3. Clean year
# ---------------------------------------------------------

df["year"] = (
    df["year"]
    .astype(str)
    .str.extract(r"(\d{4})", expand=False)
)

df["year"] = pd.to_numeric(df["year"], errors="coerce")


# ---------------------------------------------------------
# 4. Clean genre
# ---------------------------------------------------------

df["genre"] = (
    df["genre"]
    .fillna("")
    .astype(str)
    .str.replace("|", ", ", regex=False)
    .str.strip()
)

df["genre"] = df["genre"].replace("nan", "")


# ---------------------------------------------------------
# 5. Clean text fields
# ---------------------------------------------------------

TEXT_COLUMNS = [
    "title",
    "original_title",
    "story",
    "summary",
    "tagline",
    "actors",
    "genre"
]

for col in TEXT_COLUMNS:
    if col in df.columns:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )


# ---------------------------------------------------------
# 6. Build semantic text
# ---------------------------------------------------------

def build_semantic_text(row):

    parts = []

    fields = [
        ("Movie", row.get("title", "")),
        ("Language", row.get("language", "")),
        ("Genre", row.get("genre", "")),
        ("Story", row.get("story", "")),
        ("Summary", row.get("summary", "")),
        ("Actors", row.get("actors", "")),
        ("Tagline", row.get("tagline", "")),
    ]

    for label, value in fields:

        if pd.notna(value) and str(value).strip():
            text = str(value).strip()

            if text.lower() != "nan":
                parts.append(f"{label}: {text}")

    return " | ".join(parts)


df["semantic_text"] = df.apply(build_semantic_text, axis=1)


# ---------------------------------------------------------
# 7. Remove completely empty semantic records
# ---------------------------------------------------------

df = df[
    df["semantic_text"].str.len() > 20
].copy()


# ---------------------------------------------------------
# 8. Remove duplicate IMDb IDs
# ---------------------------------------------------------

before = len(df)

df = df.drop_duplicates(
    subset=["imdb_id"],
    keep="first"
)

print(f"Removed duplicate IMDb IDs: {before - len(df)}")


# ---------------------------------------------------------
# 9. Create movie_id
# ---------------------------------------------------------

df["movie_id"] = range(1, len(df) + 1)


# ---------------------------------------------------------
# 10. Select final columns
# ---------------------------------------------------------

final_columns = [
    "movie_id",
    "imdb_id",
    "title",
    "original_title",
    "year",
    "language",
    "genre",
    "story",
    "summary",
    "tagline",
    "actors",
    "runtime_minutes",
    "rating",
    "indian_votes",
    "wiki_link",
    "poster_path",
    "semantic_text"
]

final_columns = [
    col for col in final_columns
    if col in df.columns
]

df = df[final_columns]


# ---------------------------------------------------------
# 11. Save
# ---------------------------------------------------------

df.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ---------------------------------------------------------
# 12. Report
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CLEAN DATASET")
print("=" * 70)

print(f"Final rows: {len(df)}")
print(f"Final columns: {len(df.columns)}")

print("\nLanguage distribution:")
print(
    df["language"]
    .value_counts()
    .to_string()
)

print("\nMovies with story text:")
print(
    (df["story"].str.len() > 0).sum()
)

print("\nMovies with summary text:")
print(
    (df["summary"].str.len() > 0).sum()
)

print("\nMovies with semantic text:")
print(
    (df["semantic_text"].str.len() > 20).sum()
)

print("\nSaved:")
print(OUTPUT)