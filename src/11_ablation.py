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


# =========================================================
# HELPERS
# =========================================================

def clean(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value == "nan":
        return ""

    return value


def genres(value):

    value = clean(value)

    if not value:
        return set()

    value = value.replace("|", ",")

    return {
        x.strip()
        for x in value.split(",")
        if x.strip()
    }


def relevant(query_row, candidate_row):

    same_language = (
        clean(query_row["language"])
        ==
        clean(candidate_row["language"])
    )

    shared_genre = bool(
        genres(query_row["genre"])
        &
        genres(candidate_row["genre"])
    )

    return (
        same_language
        and
        shared_genre
    )


# =========================================================
# VALID MOVIES
# =========================================================

valid = []

for idx in range(len(metadata)):

    row = metadata.iloc[idx]

    if (
        clean(row["language"])
        and genres(row["genre"])
    ):
        valid.append(idx)


rng = np.random.default_rng(42)

sample_indices = rng.choice(
    valid,
    size=min(SAMPLE_SIZE, len(valid)),
    replace=False
)


# =========================================================
# METRICS
# =========================================================

models = {

    "Semantic Only": {
        "semantic": 1.0,
        "language": 0.0,
        "genre": 0.0
    },

    "Semantic + Language": {
        "semantic": 0.80,
        "language": 0.20,
        "genre": 0.0
    },

    "Full Hybrid": {
        "semantic": 0.70,
        "language": 0.20,
        "genre": 0.10
    }

}


results = {}


# =========================================================
# EVALUATION
# =========================================================

for model_name, weights in models.items():

    precision5 = []
    precision10 = []
    ndcg10 = []

    for query_idx in sample_indices:

        query_vector = embeddings[
            query_idx
        ].reshape(1, -1)


        scores, indices = index.search(
            query_vector,
            CANDIDATE_K + 1
        )


        query_row = metadata.iloc[
            query_idx
        ]


        candidates = []


        for semantic_score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx < 0 or idx == query_idx:
                continue


            candidate_row = metadata.iloc[
                idx
            ]


            same_language = (
                clean(query_row["language"])
                ==
                clean(candidate_row["language"])
            )


            language_score = (
                1.0
                if same_language
                else 0.0
            )


            query_genres = genres(
                query_row["genre"]
            )

            candidate_genres = genres(
                candidate_row["genre"]
            )


            if query_genres:

                genre_score = len(
                    query_genres
                    &
                    candidate_genres
                ) / len(query_genres)

            else:

                genre_score = 0.0


            hybrid_score = (
                weights["semantic"]
                * float(semantic_score)
                +
                weights["language"]
                * language_score
                +
                weights["genre"]
                * genre_score
            )


            candidates.append({
                "idx": int(idx),
                "score": hybrid_score
            })


        candidates.sort(
            key=lambda x: x["score"],
            reverse=True
        )


        ranked = candidates[:TOP_K]


        relevance_flags = []


        for item in ranked:

            candidate_row = metadata.iloc[
                item["idx"]
            ]

            relevance_flags.append(
                relevant(
                    query_row,
                    candidate_row
                )
            )


        # -------------------------------------------------
        # Precision
        # -------------------------------------------------

        precision5.append(
            np.mean(
                relevance_flags[:5]
            )
        )

        precision10.append(
            np.mean(
                relevance_flags[:10]
            )
        )


        # -------------------------------------------------
        # NDCG@10
        # -------------------------------------------------

        dcg = 0.0

        for rank, rel in enumerate(
            relevance_flags,
            start=1
        ):

            if rel:

                dcg += (
                    1.0
                    /
                    np.log2(rank + 1)
                )


        ideal_count = min(
            sum(relevance_flags),
            TOP_K
        )


        idcg = 0.0

        for rank in range(
            1,
            ideal_count + 1
        ):

            idcg += (
                1.0
                /
                np.log2(rank + 1)
            )


        if idcg > 0:

            ndcg10.append(
                dcg / idcg
            )

        else:

            ndcg10.append(0.0)


    results[model_name] = {

        "Precision@5":
            np.mean(precision5),

        "Precision@10":
            np.mean(precision10),

        "NDCG@10":
            np.mean(ndcg10)

    }


# =========================================================
# REPORT
# =========================================================

print("\n" + "=" * 80)
print("DEEP MOVIE — ABLATION STUDY")
print("=" * 80)

print(
    f"\nMovies evaluated: "
    f"{len(sample_indices)}"
)

print(
    "\nRelevance = same language "
    "AND at least one shared genre."
)


print("\n" + "-" * 80)

print(
    f"{'Model':<25}"
    f"{'P@5':>12}"
    f"{'P@10':>12}"
    f"{'NDCG@10':>14}"
)

print("-" * 80)


for model_name, metrics in results.items():

    print(
        f"{model_name:<25}"
        f"{metrics['Precision@5']:>12.4f}"
        f"{metrics['Precision@10']:>12.4f}"
        f"{metrics['NDCG@10']:>14.4f}"
    )


print("-" * 80)

print(
    "\nThis is an ablation study showing the effect "
    "of adding metadata signals to semantic retrieval."
)

print(
    "\nMetrics are metadata-based proxy measures, "
    "not human relevance judgments."
)

print("=" * 80)