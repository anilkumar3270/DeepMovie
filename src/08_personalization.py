import numpy as np
import pandas as pd
import faiss


import os

# =========================================================
# PATHS
# =========================================================

EMBEDDINGS_PATH = r"data\movie_embeddings.npy"
INDEX_PATH = r"data\movie_faiss.index"
METADATA_PATH = r"data\indian_movies_master.csv" if os.path.exists(r"data\indian_movies_master.csv") else r"data\indian_movies_clean.csv"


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


# =========================================================
# CLEAN TITLES
# =========================================================

metadata["title_clean"] = (
    metadata["title"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


# =========================================================
# FIND MOVIE
# =========================================================

def find_movie(title):

    query = title.lower().strip()

    exact = metadata[
        metadata["title_clean"] == query
    ]

    if len(exact) > 0:

        return int(exact.index[0])


    partial = metadata[
        metadata["title_clean"].str.contains(
            query,
            na=False,
            regex=False
        )
    ]

    if len(partial) == 1:

        return int(partial.index[0])


    return None


# =========================================================
# CREATE USER PROFILE
# =========================================================

def create_user_profile(movie_titles):

    movie_indices = []

    for title in movie_titles:

        idx = find_movie(title)

        if idx is not None:

            movie_indices.append(idx)

        else:

            print(
                f"Warning: movie not found: {title}"
            )


    if not movie_indices:

        return None, []


    # Get embeddings for selected movies

    user_vectors = embeddings[
        movie_indices
    ]


    # Average the movie vectors

    profile = np.mean(
        user_vectors,
        axis=0
    )


    # Normalize

    norm = np.linalg.norm(
        profile
    )

    if norm > 0:

        profile = (
            profile / norm
        )


    profile = profile.astype(
        "float32"
    )


    return profile, movie_indices


# =========================================================
# PERSONALIZED RECOMMENDATIONS
# =========================================================

def personalized_recommendations(
    movie_titles,
    top_k=10
):

    profile, selected_indices = (
        create_user_profile(
            movie_titles
        )
    )


    if profile is None:

        return pd.DataFrame()


    query = profile.reshape(
        1,
        -1
    )


    scores, indices = index.search(
        query,
        top_k + len(selected_indices) + 20
    )


    results = []


    selected_set = set(
        selected_indices
    )


    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue


        # Don't recommend movies
        # the user already selected.

        if idx in selected_set:
            continue


        row = metadata.iloc[
            idx
        ]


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
                row.get(
                    "rating",
                    ""
                ),

            "personalization_score":
                float(score)

        })


        if len(results) >= top_k:

            break


    return pd.DataFrame(
        results
    )


# =========================================================
# DEMO
# =========================================================

print("\n" + "=" * 80)
print("DEEP MOVIE — PERSONALIZED RECOMMENDATION")
print("=" * 80)


print(
    "\nExample user profile:"
)

print(
    "Fidaa, 100% Love, A Aa"
)


history = [
    "Fidaa",
    "100% Love",
    "A Aa"
]


print(
    "\nCreating user preference profile..."
)


profile, indices = (
    create_user_profile(
        history
    )
)


if profile is not None:

    print(
        f"Movies found: {len(indices)}"
    )

    print(
        f"Profile dimensions: "
        f"{profile.shape[0]}"
    )


    print(
        "\nPersonalized recommendations:"
    )


    recommendations = (
        personalized_recommendations(
            history,
            top_k=10
        )
    )


    for i, row in recommendations.iterrows():

        print(
            f"{i + 1}. "
            f"{row['title']} "
            f"({row['year']}) | "
            f"{row['language']} | "
            f"{row['genre']} | "
            f"Score: "
            f"{row['personalization_score']:.3f}"
        )

else:

    print(
        "Could not create user profile."
    )