import numpy as np


def create_user_profile(
    embeddings,
    movie_indices
):
    """
    Create a user preference vector by averaging
    the embeddings of movies selected by the user.
    """

    if not movie_indices:
        return None


    vectors = embeddings[
        movie_indices
    ]


    profile = np.mean(
        vectors,
        axis=0
    )


    norm = np.linalg.norm(
        profile
    )


    if norm > 0:

        profile = profile / norm


    return profile.astype(
        "float32"
    )


def get_personalized_recommendations(
    embeddings,
    index,
    metadata,
    movie_indices,
    top_k=10
):
    """
    Generate personalized recommendations from
    a user's movie interaction history.
    """

    profile = create_user_profile(
        embeddings,
        movie_indices
    )


    if profile is None:
        return []


    query = profile.reshape(
        1,
        -1
    )


    scores, indices = index.search(
        query,
        top_k + len(movie_indices) + 20
    )


    selected = set(
        movie_indices
    )


    recommendations = []


    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue


        if idx in selected:
            continue


        row = metadata.iloc[
            idx
        ]


        recommendations.append({

            "index": int(idx),

            "title": row["title"],

            "year": row["year"],

            "language": row["language"],

            "genre": row["genre"],

            "rating": row.get(
                "rating",
                ""
            ),

            "score": float(score)

        })


        if len(recommendations) >= top_k:
            break


    return recommendations