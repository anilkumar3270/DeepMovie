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


# =========================================================
# LOAD DATA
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
print("DEEP MOVIE — EVALUATION")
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


def is_relevant(query_row, candidate_row):

    # Same language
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


    # At least one shared genre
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
# SAMPLE QUERIES
# =========================================================

valid_indices = []

for idx in range(len(metadata)):

    row = metadata.iloc[idx]

    if (
        clean_value(row["language"])
        and
        get_genres(row["genre"])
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
# METRIC STORAGE
# =========================================================

precision_5 = []
precision_10 = []

hit_5 = []
hit_10 = []

reciprocal_ranks = []

similarities = []


# =========================================================
# EVALUATION LOOP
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


    # Retrieve top 11 because
    # the first result is the movie itself.

    scores, indices = index.search(
        query_vector,
        TOP_K + 1
    )


    retrieved = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        if idx == query_idx:
            continue

        retrieved.append(
            (
                int(idx),
                float(score)
            )
        )


        if len(retrieved) >= TOP_K:
            break


    query_row = metadata.iloc[
        query_idx
    ]


    relevant_flags = []


    for candidate_idx, score in retrieved:

        candidate_row = metadata.iloc[
            candidate_idx
        ]


        relevant = is_relevant(
            query_row,
            candidate_row
        )


        relevant_flags.append(
            relevant
        )

        similarities.append(
            score
        )


    # -----------------------------------------------------
    # Precision@5
    # -----------------------------------------------------

    top5 = relevant_flags[:5]

    p5 = (
        sum(top5) / len(top5)
        if top5
        else 0
    )

    precision_5.append(p5)


    # -----------------------------------------------------
    # Precision@10
    # -----------------------------------------------------

    top10 = relevant_flags[:10]

    p10 = (
        sum(top10) / len(top10)
        if top10
        else 0
    )

    precision_10.append(p10)


    # -----------------------------------------------------
    # Hit Rate@5
    # -----------------------------------------------------

    hit_5.append(
        1 if any(top5)
        else 0
    )


    # -----------------------------------------------------
    # Hit Rate@10
    # -----------------------------------------------------

    hit_10.append(
        1 if any(top10)
        else 0
    )


    # -----------------------------------------------------
    # MRR
    # -----------------------------------------------------

    rr = 0.0

    for rank, relevant in enumerate(
        relevant_flags,
        start=1
    ):

        if relevant:

            rr = 1.0 / rank
            break


    reciprocal_ranks.append(rr)


    if count % 50 == 0:

        print(
            f"Evaluated "
            f"{count}/{sample_size}"
        )


# =========================================================
# FINAL METRICS
# =========================================================

mean_precision_5 = np.mean(
    precision_5
)

mean_precision_10 = np.mean(
    precision_10
)

mean_hit_5 = np.mean(
    hit_5
)

mean_hit_10 = np.mean(
    hit_10
)

mrr = np.mean(
    reciprocal_ranks
)

mean_similarity = np.mean(
    similarities
)


# =========================================================
# REPORT
# =========================================================

print("\n" + "=" * 75)
print("EVALUATION RESULTS")
print("=" * 75)

print(
    f"\nPrecision@5:       "
    f"{mean_precision_5:.4f}"
)

print(
    f"Precision@10:      "
    f"{mean_precision_10:.4f}"
)

print(
    f"Hit Rate@5:        "
    f"{mean_hit_5:.4f}"
)

print(
    f"Hit Rate@10:       "
    f"{mean_hit_10:.4f}"
)

print(
    f"MRR:               "
    f"{mrr:.4f}"
)

print(
    f"Avg Similarity:    "
    f"{mean_similarity:.4f}"
)


# =========================================================
# INTERPRETATION
# =========================================================

print("\n" + "-" * 75)

print("Evaluation definition:")
print(
    "A recommendation is considered relevant when it "
    "shares the same language and at least one genre "
    "with the query movie."
)

print(
    "\nThese metrics are metadata-based proxy metrics, "
    "not human relevance judgments."
)

print(
    "\nRandom seed: 42"
)

print(
    f"Movies evaluated: {sample_size}"
)

print("=" * 75)