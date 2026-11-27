import streamlit as st
import pandas as pd
import numpy as np
import faiss
import re

from sentence_transformers import SentenceTransformer


import os

# =========================================================
# PATHS
# =========================================================

INDEX_PATH = r"data\movie_faiss.index"
METADATA_PATH = r"data\indian_movies_master.csv" if os.path.exists(r"data\indian_movies_master.csv") else r"data\indian_movies_clean.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# =========================================================
# LOAD
# =========================================================

print("Loading model...")

model = SentenceTransformer(MODEL_NAME)

print("Loading FAISS index...")

index = faiss.read_index(INDEX_PATH)

print("Loading metadata...")

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
)


# =========================================================
# PREPARE METADATA
# =========================================================

metadata["title_clean"] = (
    metadata["title"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

metadata["language"] = (
    metadata["language"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


# =========================================================
# HELPERS
# =========================================================

def clean_value(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() == "nan":
        return ""

    return value


def format_year(value):

    try:
        return str(int(float(value)))
    except:
        return "—"


def get_genres(value):

    value = clean_value(value)

    if not value:
        return []

    value = value.replace("|", ",")

    return [
        x.strip()
        for x in value.split(",")
        if x.strip()
    ]


# =========================================================
# RECOMMENDER
# =========================================================

def recommend_movies(movie_index, top_k=5):

    vector = index.reconstruct(
        int(movie_index)
    )

    vector = np.array(
        [vector]
    ).astype("float32")

    scores, indices = index.search(
        vector,
        101
    )

    selected = metadata.iloc[
        movie_index
    ]

    selected_language = clean_value(
        selected["language"]
    ).lower()

    selected_genres = {
        x.lower()
        for x in get_genres(
            selected["genre"]
        )
    }

    recommendations = []

    for semantic_score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0 or idx == movie_index:
            continue

        row = metadata.iloc[idx]

        candidate_language = clean_value(
            row["language"]
        ).lower()

        candidate_genres = {
            x.lower()
            for x in get_genres(
                row["genre"]
            )
        }

        language_score = (
            1.0
            if candidate_language == selected_language
            else 0.0
        )

        if selected_genres:

            genre_score = len(
                selected_genres &
                candidate_genres
            ) / len(
                selected_genres
            )

        else:

            genre_score = 0.0

        final_score = (
            0.70 * float(semantic_score)
            +
            0.20 * language_score
            +
            0.10 * genre_score
        )

        recommendations.append({

            "index": int(idx),

            "title": clean_value(
                row["title"]
            ),

            "year": format_year(
                row["year"]
            ),

            "language":
                candidate_language,

            "genre":
                row["genre"],

            "score":
                final_score
        })

    recommendations.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return recommendations[:top_k]


# =========================================================
# TEST FIDAA
# =========================================================

print()
print("Searching for Fidaa...")

matches = metadata.index[
    metadata["title_clean"] == "fidaa"
].tolist()

print(
    "Fidaa matches:",
    matches
)

if not matches:

    print("ERROR: Fidaa was not found.")

else:

    movie_index = matches[0]

    print(
        "Selected index:",
        movie_index
    )

    print(
        "Selected movie:",
        metadata.iloc[movie_index]["title"]
    )

    print()
    print("Generating recommendations...")

    recommendations = recommend_movies(
        movie_index,
        top_k=5
    )

    print()
    print("RECOMMENDATIONS")
    print("=" * 60)

    for i, movie in enumerate(
        recommendations,
        start=1
    ):

        print(
            f"{i}. "
            f"{movie['title']} | "
            f"{movie['year']} | "
            f"{movie['language']} | "
            f"score: {movie['score']:.3f}"
        )

    print("=" * 60)
    print("TEST COMPLETE")