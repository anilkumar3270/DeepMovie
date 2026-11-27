import numpy as np
import pandas as pd
import faiss


# =========================================================
# CONFIG
# =========================================================

EMBEDDINGS_PATH = r"data\movie_embeddings.npy"
INDEX_PATH = r"data\movie_faiss.index"
METADATA_PATH = r"data\indian_movies_clean.csv"

SAMPLE_SIZE = 300
TOP_K = 10
CANDIDATE_K = 100


# =========================================================
# LOAD
# =========================================================

print("Loading embeddings...")

embeddings = np.load(
    EMBEDDINGS_PATH
).astype("float32")


print("Loading FAISS index...")

index = faiss.read_index(
    INDEX_PATH
)


print("Loading metadata...")

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
)


print("\n" + "=" * 75)
print("DEEP MOVIE — HYBRID EVALUATION")
print("=" * 75)

print(f"Total movies: {len(metadata)}")
print(f"Embedding dimension: {embeddings.shape[1]}")


# =========================================================
# HELPERS
# =========================================================

def clean_value(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value == "nan":
        return ""

    return value


def get_genres(value):

    value = clean_value(value)

    if not value:
        return set()

    value = value.replace("|", ",")

    return {
        x.strip()
        for x in value.split(",")
        if x.strip()
    }


def relevance(query_row, candidate_row):

    query_language = clean_value(
        query_row["language"]
    )

    candidate_language = clean_value(
        candidate_row["language"]
    )

    if not query_language:
        return False

    if query_language != candidate_language:
        return False


    query_genres = get_genres(
        query_row["genre"]
    )

    candidate_genres = get_genres(
        candidate_row["genre"]
    )


    if not query_genres or not candidate_genres:
        return False


    return bool(
        query_genres &
        candidate_genres
    )


# =========================================================
# VALID SAMPLE
# =========================================================

valid_indices = []

for idx in range(len(metadata)):

    row = metadata.iloc[idx]

    if (
        clean_value(row["language"])
        and get_genres(row["genre"])
    ):

        valid_indices.append(idx)


rng = np.random.default_rng(42)

sample_size = min(
    SAMPLE_SIZE,
    len(valid_indices)
)

sample_indices = rng.choice(
    valid_indices,
    size=sample_size,
    replace=False
)


print(
    f"\nEvaluation sample: "
    f"{sample_size} movies"
)


# =========================================================
# METRICS
# =========================================================

precision_5 = []
precision_10 = []

hit_5 = []
hit_10 = []

mrr_values = []

similarities = []


# =========================================================
# EVALUATION
# =========================================================

for count, query_idx in enumerate(
    sample_indices,
    start=1
):

    query_vector = embeddings[
        query_idx
    ].reshape(
        1,
        -1
    )


    # -----------------------------------------------------
    # Retrieve semantic candidates
    # -----------------------------------------------------

    scores, indices = index.search(
        query_vector,
        CANDIDATE_K + 1
    )


    query_row = metadata.iloc[
        query_idx
    ]


    candidates = []


    for score, candidate_idx in zip(
        scores[0],
        indices[0]
    ):

        if candidate_idx < 0:
            continue

        if candidate_idx == query_idx:
            continue


        candidate_row = metadata.iloc[
            candidate_idx
        ]


        semantic_score = float(
            score
        )


        # -------------------------------------------------
        # Language signal
        # -------------------------------------------------

        same_language = (
            clean_value(
                candidate_row["language"]
            )
            ==
            clean_value(
                query_row["language"]
            )
        )


        language_score = (
            1.0
            if same_language
            else 0.0
        )


        # -------------------------------------------------
        # Genre signal
        # -------------------------------------------------

        query_genres = get_genres(
            query_row["genre"]
        )

        candidate_genres = get_genres(
            candidate_row["genre"]
        )


        if query_genres:

            genre_score = len(
                query_genres &
                candidate_genres
            ) / len(
                query_genres
            )

        else:

            genre_score = 0.0


        # -------------------------------------------------
        # Hybrid score
        # -------------------------------------------------

        hybrid_score = (

            0.70 * semantic_score

            +

            0.20 * language_score

            +

            0.10 * genre_score

        )


        candidates.append({

            "index":
                int(candidate_idx),

            "semantic_score":
                semantic_score,

            "hybrid_score":
                hybrid_score

        })


    # -----------------------------------------------------
    # Rank candidates by hybrid score
    # -----------------------------------------------------

    candidates.sort(
        key=lambda x:
            x["hybrid_score"],
        reverse=True
    )


    ranked = candidates[:TOP_K]


    # -----------------------------------------------------
    # Relevance
    # -----------------------------------------------------

    relevant = []


    for item in ranked:

        candidate_row = metadata.iloc[
            item["index"]
        ]


        is_rel = relevance(
            query_row,
            candidate_row
        )


        relevant.append(
            is_rel
        )


        similarities.append(
            item["semantic_score"]
        )


    # -----------------------------------------------------
    # Precision@5
    # -----------------------------------------------------

    top5 = relevant[:5]

    precision_5.append(
        sum(top5) / len(top5)
    )


    # -----------------------------------------------------
    # Precision@10
    # -----------------------------------------------------

    top10 = relevant[:10]

    precision_10.append(
        sum(top10) / len(top10)
    )


    # -----------------------------------------------------
    # Hit Rate
    # -----------------------------------------------------

    hit_5.append(
        1 if any(top5)
        else 0
    )

    hit_10.append(
        1 if any(top10)
        else 0
    )


    # -----------------------------------------------------
    # MRR
    # -----------------------------------------------------

    reciprocal_rank = 0.0


    for rank, is_rel in enumerate(
        relevant,
        start=1
    ):

        if is_rel:

            reciprocal_rank = (
                1.0 / rank
            )

            break


    mrr_values.append(
        reciprocal_rank
    )


    if count % 50 == 0:

        print(
            f"Evaluated "
            f"{count}/{sample_size}"
        )


# =========================================================
# FINAL RESULTS
# =========================================================

results = {

    "Precision@5":
        np.mean(precision_5),

    "Precision@10":
        np.mean(precision_10),

    "Hit Rate@5":
        np.mean(hit_5),

    "Hit Rate@10":
        np.mean(hit_10),

    "MRR":
        np.mean(mrr_values),

    "Avg Similarity":
        np.mean(similarities)

}


# =========================================================
# REPORT
# =========================================================

print("\n" + "=" * 75)
print("HYBRID EVALUATION RESULTS")
print("=" * 75)


for metric, value in results.items():

    print(
        f"{metric:<20}"
        f"{value:.4f}"
    )


print("\n" + "-" * 75)

print(
    "Hybrid score = "
    "0.70 × semantic similarity + "
    "0.20 × language match + "
    "0.10 × genre overlap"
)

print(
    "\nRelevance definition:"
)

print(
    "Same language AND at least one shared genre."
)

print(
    "\nThese are metadata-based proxy metrics, "
    "not human relevance judgments."
)

print(
    f"\nMovies evaluated: {sample_size}"
)

print(
    "Random seed: 42"
)

print("=" * 75)