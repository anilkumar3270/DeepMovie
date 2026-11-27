import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer


INPUT = r"data\indian_movies_clean.csv"

OUTPUT_EMBEDDINGS = r"data\movie_embeddings.npy"
OUTPUT_DATA = r"data\movie_embeddings_data.csv"


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------

print("Loading movie dataset...")

df = pd.read_csv(
    INPUT,
    low_memory=False
)

print(f"Movies loaded: {len(df)}")


# ---------------------------------------------------------
# 2. Prepare semantic text
# ---------------------------------------------------------

texts = (
    df["semantic_text"]
    .fillna("")
    .astype(str)
    .tolist()
)

print(f"Texts prepared: {len(texts)}")


# ---------------------------------------------------------
# 3. Load pretrained Sentence Transformer
# ---------------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading pretrained model:")
print(MODEL_NAME)

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully.")


# ---------------------------------------------------------
# 4. Generate embeddings
# ---------------------------------------------------------

print("\nGenerating embeddings...")
print("This may take a few minutes on CPU.")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)


# ---------------------------------------------------------
# 5. Save embeddings
# ---------------------------------------------------------

print("\nEmbedding shape:")
print(embeddings.shape)

np.save(
    OUTPUT_EMBEDDINGS,
    embeddings
)


# ---------------------------------------------------------
# 6. Save matching movie metadata
# ---------------------------------------------------------

metadata_columns = [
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
    "rating",
    "indian_votes",
    "wiki_link",
    "poster_path"
]

metadata_columns = [
    col for col in metadata_columns
    if col in df.columns
]

metadata = df[metadata_columns].copy()

metadata.to_csv(
    OUTPUT_DATA,
    index=False,
    encoding="utf-8-sig"
)


# ---------------------------------------------------------
# 7. Final report
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("EMBEDDING COMPLETE")
print("=" * 70)

print(f"Movies:              {len(df)}")
print(f"Embedding dimensions: {embeddings.shape[1]}")
print(f"Embedding file:      {OUTPUT_EMBEDDINGS}")
print(f"Metadata file:       {OUTPUT_DATA}")

print("\nFirst embedding:")
print(embeddings[0][:10])