import numpy as np
import pandas as pd
import faiss
import os


EMBEDDINGS = r"data\movie_embeddings.npy"
METADATA = r"data\movie_embeddings_data.csv"
INDEX_OUTPUT = r"data\movie_faiss.index"


# ---------------------------------------------------------
# 1. Load embeddings
# ---------------------------------------------------------

print("Loading embeddings...")

embeddings = np.load(EMBEDDINGS)

print("Embedding shape:", embeddings.shape)


# ---------------------------------------------------------
# 2. Make sure FAISS receives float32
# ---------------------------------------------------------

embeddings = embeddings.astype("float32")


# ---------------------------------------------------------
# 3. Create FAISS index
# ---------------------------------------------------------
#
# Our embeddings were normalized when generated.
# Therefore inner product = cosine similarity.
#

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

print("FAISS index created.")
print("Dimension:", dimension)


# ---------------------------------------------------------
# 4. Add embeddings
# ---------------------------------------------------------

index.add(embeddings)

print("Vectors added:", index.ntotal)


# ---------------------------------------------------------
# 5. Save index
# ---------------------------------------------------------

faiss.write_index(
    index,
    INDEX_OUTPUT
)

print("\n" + "=" * 70)
print("FAISS INDEX COMPLETE")
print("=" * 70)

print("Vectors:", index.ntotal)
print("Dimensions:", dimension)
print("Saved:", INDEX_OUTPUT)


# ---------------------------------------------------------
# 6. Quick sanity check
# ---------------------------------------------------------

metadata = pd.read_csv(
    METADATA,
    low_memory=False
)

query_vector = embeddings[0].reshape(1, -1)

scores, indices = index.search(
    query_vector,
    5
)

print("\nSample nearest movies:")

for rank, (idx, score) in enumerate(
    zip(indices[0], scores[0]),
    start=1
):

    title = metadata.iloc[idx]["title"]

    print(
        f"{rank}. {title} "
        f"(similarity: {score:.4f})"
    )