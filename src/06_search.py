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
# LOAD FAISS + METADATA
# =========================================================

print("Loading FAISS index...")

index = faiss.read_index(INDEX_PATH)

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
)

print(f"Movies loaded: {len(metadata)}")
print(f"FAISS vectors: {index.ntotal}")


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
# SEMANTIC SEARCH
# =========================================================

def semantic_search(query, top_k=100):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        results.append({
            "index": int(idx),
            "semantic_score": float(score)
        })

    return results


# =========================================================
# TITLE SEARCH
# =========================================================

def title_candidates(query):

    query = query.lower().strip()

    if not query:
        return []

    candidates = []

    for idx, title in enumerate(metadata["title_clean"]):

        if not title:
            continue

        # Exact title
        if title == query:

            candidates.append(
                (idx, 1.0)
            )

        # Title starts with query
        elif title.startswith(query):

            candidates.append(
                (idx, 0.90)
            )

        # Query occurs inside title
        elif query in title:

            candidates.append(
                (idx, 0.80)
            )

    return candidates


# =========================================================
# TITLE TOKEN SCORE
# =========================================================

def title_token_score(query, title):

    query_tokens = set(
        re.findall(
            r"\w+",
            query.lower()
        )
    )

    title_tokens = set(
        re.findall(
            r"\w+",
            title.lower()
        )
    )

    if not query_tokens:
        return 0.0

    overlap = (
        query_tokens &
        title_tokens
    )

    return len(overlap) / len(query_tokens)


# =========================================================
# HYBRID SEARCH
# =========================================================

def search_movies(
    query,
    top_k=10,
    language=None,
    genre=None,
    year=None
):

    # -----------------------------------------------------
    # 1. Get semantic candidates
    # -----------------------------------------------------

    semantic_candidates = semantic_search(
        query,
        top_k=100
    )

    candidate_scores = {}

    for candidate in semantic_candidates:

        idx = candidate["index"]

        candidate_scores[idx] = {
            "semantic_score":
                candidate["semantic_score"],
            "title_score": 0.0
        }


    # -----------------------------------------------------
    # 2. Add direct title candidates
    # -----------------------------------------------------

    direct_titles = title_candidates(query)

    for idx, score in direct_titles:

        if idx not in candidate_scores:

            candidate_scores[idx] = {
                "semantic_score": 0.0,
                "title_score": score
            }

        else:

            candidate_scores[idx]["title_score"] = max(
                candidate_scores[idx]["title_score"],
                score
            )


    # -----------------------------------------------------
    # 3. Calculate hybrid scores
    # -----------------------------------------------------

    results = []

    for idx, scores in candidate_scores.items():

        row = metadata.iloc[idx]

        semantic_score = scores["semantic_score"]

        title_score = scores["title_score"]


        # If the movie was not an exact direct title match,
        # calculate token similarity as an additional signal.

        if title_score == 0:

            title_score = title_token_score(
                query,
                str(row["title"])
            )


        # -------------------------------------------------
        # Hybrid score
        # -------------------------------------------------

        hybrid_score = (
            0.65 * semantic_score
            +
            0.35 * title_score
        )


        # -------------------------------------------------
        # Filters
        # -------------------------------------------------

        if language:

            if row["language"] != language.lower():
                continue


        if genre:

            movie_genres = str(
                row["genre"]
            ).lower()

            if genre.lower() not in movie_genres:
                continue


        if year:

            try:

                movie_year = int(
                    float(row["year"])
                )

                if movie_year != int(year):
                    continue

            except:

                continue


        results.append({

            "title": row["title"],
            "year": row["year"],
            "language": row["language"],
            "genre": row["genre"],
            "rating": row["rating"],

            "semantic_score":
                semantic_score,

            "title_score":
                title_score,

            "hybrid_score":
                hybrid_score

        })


    # -----------------------------------------------------
    # 4. Sort
    # -----------------------------------------------------

    results.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )


    return pd.DataFrame(
        results[:top_k]
    )


# =========================================================
# INTERACTIVE SEARCH
# =========================================================

print("\n" + "=" * 75)
print("DEEP MOVIE — HYBRID SEARCH")
print("=" * 75)

print("\nExamples:")
print("  rrr")
print("  fidaa")
print("  housefull")
print("  detective investigates a missing girl")
print("  romantic story between two college students")
print("  action movie involving revenge")


while True:

    query = input(
        "\nEnter movie search (or 'exit'): "
    ).strip()


    if query.lower() == "exit":
        break


    if not query:
        continue


    results = search_movies(
        query,
        top_k=10
    )


    print(
        "\n" +
        "-" * 100
    )

    print(
        f"Results for: {query}"
    )

    print(
        "-" * 100
    )


    if len(results) == 0:

        print("No results found.")
        continue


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