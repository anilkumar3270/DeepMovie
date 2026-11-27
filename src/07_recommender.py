import numpy as np
import pandas as pd
import faiss
import re

from sentence_transformers import SentenceTransformer


import os

# =========================================================
# PATHS
# =========================================================

INDEX_PATH = r"data\movie_faiss.index"
METADATA_PATH = r"data\indian_movies_master.csv" if os.path.exists(r"data\indian_movies_master.csv") else r"data\movie_embeddings_data.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# =========================================================
# LOAD MODEL
# =========================================================

print("Loading model...")

model = SentenceTransformer(MODEL_NAME)


# =========================================================
# LOAD FAISS
# =========================================================

print("Loading FAISS index...")

index = faiss.read_index(INDEX_PATH)

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
)

print(f"Movies: {len(metadata)}")
print(f"Vectors: {index.ntotal}")


# =========================================================
# CLEAN METADATA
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

metadata["genre_clean"] = (
    metadata["genre"]
    .fillna("")
    .astype(str)
    .str.lower()
)


# =========================================================
# HELPERS
# =========================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def split_genres(value):

    value = normalize_text(value)

    if not value or value == "nan":
        return set()

    value = value.replace("|", ",")

    return {
        x.strip()
        for x in value.split(",")
        if x.strip()
    }


def split_actors(value):

    value = normalize_text(value)

    if not value or value == "nan":
        return set()

    value = value.replace("|", ",")

    return {
        x.strip()
        for x in value.split(",")
        if x.strip()
    }


# =========================================================
# FIND MOVIE
# =========================================================
def find_movie(title):

    query = title.lower().strip()

    # Exact match only
    exact = metadata[
        metadata["title_clean"] == query
    ]

    if len(exact) > 0:
        return exact.index[0]

    # Partial matches
    partial = metadata[
        metadata["title_clean"].str.contains(
            query,
            na=False,
            regex=False
        )
    ]

    if len(partial) == 1:
        return partial.index[0]

    # Ambiguous or missing
    return None

# =========================================================
# HYBRID RECOMMENDER
# =========================================================

def recommend_movies(
    movie_title,
    top_k=10
):

    movie_index = find_movie(
        movie_title
    )

    if movie_index is None:

        print(
            f"\nMovie not found: {movie_title}"
        )

        return pd.DataFrame()


    selected_movie = metadata.iloc[
        movie_index
    ]


    selected_language = normalize_text(
        selected_movie["language"]
    )

    selected_genres = split_genres(
        selected_movie["genre"]
    )

    selected_actors = split_actors(
        selected_movie.get("actors", "")
    )

    selected_director = split_actors(
        selected_movie.get("director", "")
    )

    selected_series = normalize_text(
        selected_movie.get("franchise_key", "")
    )


    # -----------------------------------------------------
    # Semantic candidates
    # -----------------------------------------------------

    candidates = get_similar_candidates(
        movie_index,
        top_k=100
    )


    results = []


    for candidate in candidates:

        idx = candidate["index"]

        row = metadata.iloc[idx]

        semantic_score = candidate[
            "semantic_score"
        ]


        # -------------------------------------------------
        # Language similarity
        # -------------------------------------------------

        candidate_language = normalize_text(
            row["language"]
        )

        language_score = (
            1.0
            if (
                selected_language
                and candidate_language
                == selected_language
            )
            else 0.0
        )


        # -------------------------------------------------
        # Genre similarity
        # -------------------------------------------------

        candidate_genres = split_genres(
            row["genre"]
        )

        if selected_genres and candidate_genres:

            genre_overlap = (
                selected_genres
                &
                candidate_genres
            )

            genre_score = (
                len(genre_overlap)
                /
                len(selected_genres)
            )

        else:

            genre_score = 0.0


        # -------------------------------------------------
        # Actor similarity
        # -------------------------------------------------

        candidate_actors = split_actors(
            row.get("actors", "")
        )

        if selected_actors and candidate_actors:

            actor_overlap = (
                selected_actors
                &
                candidate_actors
            )

            actor_score = min(
                len(actor_overlap) / 2.0,
                1.0
            )

        else:

            actor_score = 0.0


        # -------------------------------------------------
        # Director similarity
        # -------------------------------------------------

        candidate_director = split_actors(
            row.get("director", "")
        )

        if selected_director and candidate_director:
            director_overlap = selected_director & candidate_director
            director_score = 1.0 if director_overlap else 0.0
        else:
            director_score = 0.0


        # -------------------------------------------------
        # Series / Franchise similarity
        # -------------------------------------------------

        candidate_series = normalize_text(
            row.get("franchise_key", "")
        )

        series_score = 1.0 if selected_series and candidate_series == selected_series else 0.0


        # -------------------------------------------------
        # Final hybrid score
        # -------------------------------------------------

        hybrid_score = (
            0.55 * semantic_score
            + 0.10 * language_score
            + 0.10 * genre_score
            + 0.10 * actor_score
            + 0.10 * director_score
            + 0.05 * series_score
        )


        results.append({

            "title":
                row["title"],

            "year":
                row["year"],

            "language":
                row["language"],

            "genre":
                row["genre"],

            "rating":
                row["rating"],

            "semantic_score":
                semantic_score,

            "language_score":
                language_score,

            "genre_score":
                genre_score,

            "actor_score":
                actor_score,

            "hybrid_score":
                hybrid_score

        })


    # -----------------------------------------------------
    # Sort
    # -----------------------------------------------------

    results.sort(
        key=lambda x:
            x["hybrid_score"],
        reverse=True
    )


    return pd.DataFrame(
        results[:top_k]
    )


# =========================================================
# INTERACTIVE PROGRAM
# =========================================================

print("\n" + "=" * 80)
print("DEEP MOVIE — HYBRID MOVIE RECOMMENDER")
print("=" * 80)

print("\nExamples:")
print("  Fidaa")
print("  Housefull")
print("  Apna Sapna Money Money")
print("  Neer Dose")

print("\nType 'exit' to quit.")


while True:

    movie_title = input(
        "\nEnter a movie title: "
    ).strip()


    if movie_title.lower() == "exit":
        break


    if not movie_title:
        continue


    selected_index = find_movie(
        movie_title
    )


    if selected_index is None:

        print(
            f"Movie not found: {movie_title}"
        )

        continue


    selected = metadata.iloc[
        selected_index
    ]


    print("\n" + "-" * 80)

    print(
        f"Selected movie: "
        f"{selected['title']}"
    )

    print(
        f"Language: "
        f"{selected['language']}"
    )

    print(
        f"Genre: "
        f"{selected['genre']}"
    )

    print("-" * 80)


    results = recommend_movies(
        movie_title,
        top_k=10
    )


    if results.empty:
        continue


    print("\nRecommended movies:\n")


    for i, row in results.iterrows():

        print(
            f"{i + 1}. "
            f"{row['title']} "
            f"({row['year']}) | "
            f"{row['language']} | "
            f"{row['genre']} | "
            f"Score: "
            f"{row['hybrid_score']:.3f}"
        )