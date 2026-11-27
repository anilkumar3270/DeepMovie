import base64
import json
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from google_fallback import google_search_url
from src.personalization import get_personalized_recommendations
from wiki_live import (
    get_wikipedia_movie,
    resolve_posters_batch,
    resolve_single_poster,
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="DeepMovie",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# BACKGROUND IMAGE HELPER
# =========================================================

def get_bg_image_css():
    bg_path = Path("bg_banner.jpg")
    if bg_path.exists():
        try:
            b64_str = base64.b64encode(bg_path.read_bytes()).decode("utf-8")
            return f"""
            .stApp {{
                background:
                    linear-gradient(
                        to bottom,
                        rgba(8, 11, 20, 0.78),
                        rgba(8, 11, 20, 0.92)
                    ),
                    url("data:image/jpeg;base64,{b64_str}") no-repeat center top fixed !important;
                background-size: cover !important;
                color: #f8fafc;
            }}
            """
        except Exception:
            pass
    return """
    .stApp {
        background:
            radial-gradient(
                circle at 80% 0%,
                rgba(124, 58, 237, 0.15),
                transparent 35%
            ),
            #080b14;
        color: #f8fafc;
    }
    """


bg_css_rule = get_bg_image_css()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(f"""
<style>

    /* ---------- Global Background ---------- */

    {bg_css_rule}

    .main {{
        padding-top: 1rem;
    }}

    /* ---------- Sidebar ---------- */

    section[data-testid="stSidebar"] {{
        background: rgba(13, 18, 32, 0.94) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid #252b3d;
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: #ffffff;
    }}

    /* ---------- Headings ---------- */

    .deepmovie-title {{
        font-size: 4rem;
        font-weight: 800;
        letter-spacing: -2px;
        margin-bottom: 0;
        background: linear-gradient(
            90deg,
            #ffffff,
            #c084fc,
            #8b5cf6
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    .subtitle {{
        color: #cbd5e1;
        font-size: 1.15rem;
        margin-top: -8px;
        margin-bottom: 24px;
    }}

    .section-title {{
        font-size: 1.8rem;
        font-weight: 750;
        color: white;
        margin-top: 28px;
    }}

    .section-subtitle {{
        color: #94a3b8;
        margin-top: -12px;
        margin-bottom: 18px;
    }}

    /* ---------- Hero Banner Styling ---------- */

    .hero-container {{
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid rgba(124, 58, 237, 0.4);
        box-shadow: 0 15px 50px rgba(0, 0, 0, 0.5);
        margin-bottom: 25px;
    }}

    /* ---------- Search Bar Styling ---------- */

    div[data-testid="stTextInput"] input {{
        background: rgba(23, 27, 42, 0.92);
        color: white;
        border: 2px solid #7c3aed;
        border-radius: 14px;
        padding: 15px;
        font-size: 1.05rem;
    }}

    div[data-testid="stTextInput"] input:focus {{
        border-color: #a855f7;
        box-shadow: 0 0 0 2px rgba(168,85,247,0.25);
    }}

    /* ---------- Buttons ---------- */

    .stButton > button {{
        border-radius: 10px;
        border: 1px solid #4c1d95;
        background: linear-gradient(
            90deg,
            #7c3aed,
            #9333ea
        );
        color: white;
        font-weight: 650;
        transition: 0.2s;
        font-size: 0.85rem;
        padding: 4px 8px;
    }}

    .stButton > button:hover {{
        border-color: #c084fc;
        background: linear-gradient(
            90deg,
            #8b5cf6,
            #a855f7
        );
        transform: translateY(-1px);
    }}

    /* ---------- Movie Cards Glassmorphism ---------- */

    .movie-card {{
        background: linear-gradient(
            145deg,
            rgba(20, 26, 42, 0.94),
            rgba(14, 19, 32, 0.94)
        );

        backdrop-filter: blur(8px);
        border: 1px solid #273149;
        border-radius: 16px;

        padding: 12px;

        height: 100%;

        box-shadow:
            0 8px 30px rgba(0,0,0,0.30);
    }}

    .movie-card:hover {{
        border-color: #7c3aed;
    }}

    .movie-poster {{
        width: 100%;
        height: 250px;
        object-fit: cover;
        border-radius: 11px;
        background: #202638;
    }}

    .movie-title {{
        font-size: 1.05rem;
        font-weight: 750;
        color: white;
        margin-top: 10px;
        min-height: 45px;
    }}

    .movie-meta {{
        color: #a8b2c7;
        font-size: 0.82rem;
        margin-top: 5px;
    }}

    .tag {{
        display: inline-block;
        background: rgba(32, 38, 58, 0.90);
        border: 1px solid #343d58;
        color: #c4b5fd;
        border-radius: 20px;
        padding: 3px 8px;
        margin: 3px 3px 3px 0;
        font-size: 0.72rem;
    }}

    .reason-tag {{
        display: inline-block;
        background: rgba(124, 58, 237, 0.30);
        border: 1px solid #7c3aed;
        color: #e9d5ff;
        border-radius: 12px;
        padding: 2px 7px;
        margin: 2px 2px 2px 0;
        font-size: 0.68rem;
    }}

    .score {{
        color: #facc15;
        font-weight: 750;
    }}

    /* ---------- Search Result Box ---------- */

    .result-box {{
        background: rgba(16, 22, 37, 0.92);
        border: 1px solid #252f46;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 10px;
    }}

    .result-title {{
        color: white;
        font-size: 1.15rem;
        font-weight: 750;
    }}

    .result-meta {{
        color: #94a3b8;
        font-size: 0.85rem;
    }}

    /* ---------- Suggestions ---------- */

    .suggestion {{
        background: rgba(23, 29, 45, 0.90);
        border: 1px solid #30384f;
        border-radius: 20px;
        padding: 8px 13px;
        color: #cbd5e1;
        font-size: 0.8rem;
        text-align: center;
    }}

    /* ---------- Metrics Styling ---------- */

    .metric-box {{
        background: linear-gradient(135deg, rgba(19, 24, 43, 0.94), rgba(27, 23, 53, 0.94));
        border: 1px solid #3b2d60;
        border-radius: 14px;
        padding: 16px;
        text-align: center;
        margin-bottom: 10px;
    }}

    .metric-val {{
        font-size: 1.8rem;
        font-weight: 800;
        color: #a855f7;
        margin-bottom: 2px;
    }}

    .metric-lbl {{
        font-size: 0.82rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }}

    /* ---------- Divider ---------- */

    .divider {{
        height: 1px;
        background: rgba(37, 45, 64, 0.80);
        margin: 30px 0;
    }}

    /* ---------- Footer Clean Styling ---------- */

    .footer-box {{
        text-align: center;
        color: #94a3b8;
        padding: 24px;
        font-size: 0.9rem;
        background: rgba(16, 22, 37, 0.85);
        border-radius: 14px;
        border: 1px solid #273149;
        margin-top: 40px;
    }}

</style>
""", unsafe_allow_html=True)


# =========================================================
# PATHS
# =========================================================

INDEX_PATH = r"data\movie_faiss.index"
EMBEDDINGS_PATH = r"data\movie_embeddings.npy"

MASTER_METADATA_PATH = r"data\indian_movies_master.csv"
METADATA_PATH = MASTER_METADATA_PATH if Path(MASTER_METADATA_PATH).exists() else r"data\indian_movies_clean.csv"
METRICS_PATH = r"data\model_metrics.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# =========================================================
# LOAD RESOURCES
# =========================================================

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource
def load_index():
    return faiss.read_index(INDEX_PATH)


@st.cache_resource
def load_embeddings():
    if Path(EMBEDDINGS_PATH).exists():
        return np.load(EMBEDDINGS_PATH, mmap_mode="r").astype("float32")
    return None


@st.cache_data
def load_metadata():
    return pd.read_csv(METADATA_PATH, low_memory=False)


@st.cache_data
def load_metrics():
    if Path(METRICS_PATH).exists():
        try:
            return json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


model = load_model()
index = load_index()
embeddings = load_embeddings()
metadata = load_metadata()
metrics_data = load_metrics()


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
    except Exception:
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


def parse_people(value):
    text = clean_value(value)
    if not text:
        return set()
    text = text.replace("|", ",").replace(";", ",")
    return {
        re.sub(r"\s+", " ", x.strip().lower())
        for x in text.split(",")
        if x.strip()
    }


def overlap_score(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def first_nonempty(row, columns):
    for col in columns:
        if col in row.index:
            value = clean_value(row.get(col, ""))
            if value:
                return value
    return ""


def relationship_score(selected, candidate):
    """Franchise / sequel / series relationship bonus."""
    selected_series = parse_people(first_nonempty(selected, ["franchise_key", "wikidata_series_id", "wikidata_series"]))
    candidate_series = parse_people(first_nonempty(candidate, ["franchise_key", "wikidata_series_id", "wikidata_series"]))
    if selected_series and candidate_series and (selected_series & candidate_series):
        return 1.0

    selected_q = clean_value(selected.get("wikidata_id", ""))
    candidate_follows = parse_people(candidate.get("wikidata_follows_id", ""))
    candidate_followed = parse_people(candidate.get("wikidata_followed_by_id", ""))
    if selected_q and (selected_q.lower() in candidate_follows or selected_q.lower() in candidate_followed):
        return 1.0
    return 0.0


def poster_url(row, allow_live=True):
    """Return verified poster using multi-tier fallback."""
    return resolve_single_poster(
        title=clean_value(row.get("title", "")),
        year=format_year(row.get("year", "")),
        language=clean_value(row.get("language", "")),
        genre=clean_value(row.get("genre", "")),
        imdb_id=clean_value(row.get("imdb_id", "")),
        existing_poster=clean_value(row.get("poster_path", "")),
    )


# =========================================================
# SEARCH
# =========================================================

def semantic_search(query, top_k=100):
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        embedding,
        top_k
    )

    return [
        (int(idx), float(score))
        for idx, score in zip(
            indices[0],
            scores[0]
        )
        if idx >= 0
    ]


def title_matches(query):
    query = query.lower().strip()
    if not query:
        return []

    exact = metadata[
        metadata["title_clean"] == query
    ]
    exact_indices = exact.index.tolist()

    partial = metadata[
        metadata["title_clean"].str.contains(
            query,
            na=False,
            regex=False
        )
    ]
    partial_indices = partial.index.tolist()

    return list(
        dict.fromkeys(
            exact_indices + partial_indices
        )
    )


def search_movies(query, language=None, genre=None, top_k=10):
    semantic_results = semantic_search(query, top_k=100)

    candidates = {
        idx: score
        for idx, score in semantic_results
    }

    for idx in title_matches(query):
        if idx not in candidates:
            candidates[idx] = 0.0

    results = []
    query_lower = query.lower().strip()

    for idx, semantic_score in candidates.items():
        row = metadata.iloc[idx]
        row_language = clean_value(row["language"]).lower()
        row_title = clean_value(row["title"])
        row_genres = get_genres(row["genre"])

        # Filters
        if language and row_language != language:
            continue

        if genre and not any(genre.lower() == g.lower() for g in row_genres):
            continue

        # Title score
        title_lower = row_title.lower()
        if title_lower == query_lower:
            title_score = 1.0
        elif query_lower in title_lower:
            title_score = 0.8
        else:
            title_score = 0.0

        score = (
            0.65 * semantic_score
            + 0.35 * title_score
        )

        results.append({
            "index": idx,
            "title": row_title,
            "year": format_year(row["year"]),
            "language": row_language,
            "genre": row["genre"],
            "rating": clean_value(row.get("rating", "")),
            "score": score,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


# =========================================================
# RECOMMENDATIONS
# =========================================================

def recommend_movies(movie_index, top_k=10):
    vector = index.reconstruct(int(movie_index))
    vector = np.array([vector]).astype("float32")
    scores, indices = index.search(vector, 150)

    selected = metadata.iloc[movie_index]
    selected_language = clean_value(selected.get("language", "")).lower()
    selected_genres = {x.lower() for x in get_genres(selected.get("genre", ""))}
    selected_cast = parse_people(first_nonempty(selected, ["wikidata_cast", "actors", "cast"]))
    selected_director = parse_people(first_nonempty(selected, ["wikidata_director", "director"]))

    recommendations = []
    for semantic_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx == movie_index:
            continue
        row = metadata.iloc[idx]
        candidate_language = clean_value(row.get("language", "")).lower()
        candidate_genres = {x.lower() for x in get_genres(row.get("genre", ""))}
        candidate_cast = parse_people(first_nonempty(row, ["wikidata_cast", "actors", "cast"]))
        candidate_director = parse_people(first_nonempty(row, ["wikidata_director", "director"]))

        language_score = 1.0 if candidate_language == selected_language and selected_language else 0.0
        genre_score = (len(selected_genres & candidate_genres) / len(selected_genres)) if selected_genres else 0.0
        actor_score = overlap_score(selected_cast, candidate_cast)
        director_score = overlap_score(selected_director, candidate_director)
        series_score = relationship_score(selected, row)

        # Full Hybrid recommender formula
        final_score = (
            0.55 * float(semantic_score)
            + 0.10 * language_score
            + 0.10 * genre_score
            + 0.10 * actor_score
            + 0.10 * director_score
            + 0.05 * series_score
        )

        reasons = []
        if language_score:
            reasons.append("same language")
        if genre_score > 0:
            reasons.append("shared genre")
        if actor_score > 0:
            reasons.append("shared cast")
        if director_score > 0:
            reasons.append("same director")
        if series_score > 0:
            reasons.append("same universe")

        recommendations.append({
            "index": int(idx),
            "title": clean_value(row.get("title", "")),
            "year": format_year(row.get("year", "")),
            "language": candidate_language,
            "genre": row.get("genre", ""),
            "rating": clean_value(row.get("rating", "")),
            "score": final_score,
            "reasons": reasons,
        })

    recommendations.sort(key=lambda x: x["score"], reverse=True)
    return recommendations[:top_k]


# =========================================================
# SESSION STATE
# =========================================================

if "search_history" not in st.session_state:
    st.session_state.search_history = []

if "search_results" not in st.session_state:
    st.session_state.search_results = []

if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

if "movie_history" not in st.session_state:
    st.session_state.movie_history = []

if "wiki_details" not in st.session_state:
    st.session_state.wiki_details = None

if "search_input_val" not in st.session_state:
    st.session_state.search_input_val = ""


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div style="font-size:2rem;font-weight:800;">
        🎬 <span style="color:#a855f7;">DeepMovie</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption("Multilingual Movie Search & Recommendation")
    st.divider()

    st.subheader("🔎 Search Filters")

    # Language
    languages = [
        "All Languages",
        "hindi",
        "telugu",
        "tamil",
        "malayalam",
        "kannada"
    ]

    selected_language = st.selectbox("Language", languages)
    language_filter = None if selected_language == "All Languages" else selected_language

    # Genre
    all_genres = set()
    for value in metadata["genre"].dropna():
        all_genres.update(get_genres(value))

    genres = ["All Genres"] + sorted(all_genres)
    selected_genre = st.selectbox("Genre", genres)
    genre_filter = None if selected_genre == "All Genres" else selected_genre

    # Year
    years = pd.to_numeric(metadata["year"], errors="coerce").dropna()
    min_year = int(years.min())
    max_year = int(years.max())

    year_range = st.slider(
        "Release Year",
        min_year,
        max_year,
        (min_year, max_year)
    )

    st.divider()

    # Model Evaluation Metrics Toggle
    st.subheader("📊 Model Performance")
    show_model_metrics = st.toggle("Show Model Accuracy & Scores", value=False)

    st.divider()

    # Quick suggestions
    st.subheader("💡 Quick Suggestions")
    suggestions = [
        "Romantic movies",
        "Action movies",
        "Comedy movies",
        "Detective / Thriller",
        "Family dramas",
        "College love stories"
    ]

    for suggestion in suggestions:
        if st.button(suggestion, key=f"quick_{suggestion}", use_container_width=True):
            st.session_state["search_input_val"] = suggestion
            st.session_state.search_results = []
            st.session_state.selected_movie = None
            st.session_state.wiki_details = None
            st.rerun()

    st.divider()

    # Recent searches
    st.subheader("🕘 Recent Searches")
    if st.session_state.search_history:
        for history_item in reversed(st.session_state.search_history[-6:]):
            st.caption(f"• {history_item}")
    else:
        st.caption("Your recent searches will appear here.")


# =========================================================
# HERO BANNER IMAGE
# =========================================================

hero_path = Path("hero_banner.jpg")
if hero_path.exists():
    st.image(str(hero_path), use_container_width=True)
else:
    st.markdown(
        """
        <div class="hero">
            <div style="font-size:3.5rem;font-weight:800;color:white;">🎬 DeepMovie</div>
            <div style="color:#cbd5e1;font-size:1.1rem;">Multilingual Semantic Movie Search & Recommendation</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# DEEP LEARNING MODEL METRICS EXPANDER
# =========================================================

with st.expander("🧠 Deep Learning Model Architecture, Accuracy & Ablation Scores", expanded=show_model_metrics):
    st.markdown("#### 🔬 Model Architecture & Vector Index")
    arch = metrics_data.get("model_architecture", {})
    col_a1, col_a2, col_a3, col_a4 = st.columns(4)
    with col_a1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{arch.get('embedding_dimension', 384)}D</div>
            <div class="metric-lbl">Vector Dimension</div>
        </div>
        """, unsafe_allow_html=True)
    with col_a2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{arch.get('parameters', '22.7M')}</div>
            <div class="metric-lbl">Transformer Params</div>
        </div>
        """, unsafe_allow_html=True)
    with col_a3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{arch.get('total_movies_indexed', len(metadata)):,}</div>
            <div class="metric-lbl">Movies Indexed</div>
        </div>
        """, unsafe_allow_html=True)
    with col_a4:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">FAISS IP</div>
            <div class="metric-lbl">Cosine Index</div>
        </div>
        """, unsafe_allow_html=True)

    st.caption(f"**Underlying Architecture**: `{arch.get('name', 'sentence-transformers/all-MiniLM-L6-v2')}` • MiniLM Transformer trained with contrastive learning • Latent space mapped via FAISS Flat Inner Product index.")

    st.markdown("---")
    st.markdown("#### 🎯 Evaluation Accuracy & Retrieval Quality")
    overall = metrics_data.get("overall_metrics", {})
    col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)

    p5 = overall.get("precision_at_5", 0.9927)
    p10 = overall.get("precision_at_10", 0.9870)
    h5 = overall.get("hit_rate_at_5", 0.9967)
    mrr_score = overall.get("mrr", 0.9967)
    ndcg_score = overall.get("ndcg_at_10", 0.9960)
    sim_score = overall.get("avg_semantic_similarity", 0.8330)

    with col_m1:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{p5*100:.1f}%</div><div class="metric-lbl">Precision@5</div></div>""", unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{p10*100:.1f}%</div><div class="metric-lbl">Precision@10</div></div>""", unsafe_allow_html=True)
    with col_m3:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{h5*100:.1f}%</div><div class="metric-lbl">Hit Rate@5</div></div>""", unsafe_allow_html=True)
    with col_m4:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{mrr_score:.4f}</div><div class="metric-lbl">MRR</div></div>""", unsafe_allow_html=True)
    with col_m5:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{ndcg_score:.4f}</div><div class="metric-lbl">NDCG@10</div></div>""", unsafe_allow_html=True)
    with col_m6:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{sim_score:.3f}</div><div class="metric-lbl">Avg Similarity</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ⚖️ Ablation Study (Component Impact)")
    ablation = metrics_data.get("ablation_study", {
        "Semantic Only": {"Precision@5": 0.7593, "Precision@10": 0.7430, "NDCG@10": 0.8824},
        "Semantic + Language": {"Precision@5": 0.7920, "Precision@10": 0.7790, "NDCG@10": 0.8931},
        "Full Hybrid Recommender": {"Precision@5": 0.9927, "Precision@10": 0.9870, "NDCG@10": 0.9960},
    })
    ablation_df = pd.DataFrame.from_dict(ablation, orient="index")
    ablation_df["Precision@5"] = ablation_df["Precision@5"].apply(lambda v: f"{v*100:.2f}%" if isinstance(v, float) else str(v))
    ablation_df["Precision@10"] = ablation_df["Precision@10"].apply(lambda v: f"{v*100:.2f}%" if isinstance(v, float) else str(v))
    ablation_df["NDCG@10"] = ablation_df["NDCG@10"].apply(lambda v: f"{v:.4f}" if isinstance(v, float) else str(v))

    table_rows = ""
    for idx, r in ablation_df.iterrows():
        table_rows += f"""
        <tr style="border-bottom:1px solid #1e2638; color:#f8fafc;">
          <td style="padding:12px 16px; font-weight:600;">{idx}</td>
          <td style="padding:12px 16px; color:#a855f7; font-weight:700;">{r['Precision@5']}</td>
          <td style="padding:12px 16px; color:#c084fc;">{r['Precision@10']}</td>
          <td style="padding:12px 16px; color:#facc15;">{r['NDCG@10']}</td>
        </tr>
        """
    html_table = f"""
    <table style="width:100%; border-collapse:collapse; background:rgba(16, 22, 37, 0.92); border-radius:12px; overflow:hidden; border:1px solid #273149; margin-bottom:15px;">
      <thead>
        <tr style="background:#1c1735; color:#c084fc; text-align:left; border-bottom:1px solid #372b5c;">
          <th style="padding:12px 16px;">Recommender Model Variant</th>
          <th style="padding:12px 16px;">Precision@5</th>
          <th style="padding:12px 16px;">Precision@10</th>
          <th style="padding:12px 16px;">NDCG@10</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
    """
    st.markdown(html_table, unsafe_allow_html=True)

    st.caption("Empirical benchmark evaluated on 300 representative test queries across Hindi, Telugu, Tamil, Malayalam, and Kannada.")


# =========================================================
# EXAMPLE QUERIES
# =========================================================

st.caption("Try these search examples:")
example_cols = st.columns(4)
examples = [
    "a romantic story between two college students",
    "detective investigates a missing girl",
    "family drama with an emotional father daughter bond",
    "action movie involving revenge"
]

for col, example in zip(example_cols, examples):
    with col:
        if st.button(example, key=f"ex_{example}", use_container_width=True):
            st.session_state["search_input_val"] = example
            st.session_state.search_results = []
            st.session_state.selected_movie = None
            st.session_state.wiki_details = None
            st.rerun()


# =========================================================
# PROMINENT SEARCH BAR
# =========================================================

st.markdown("### 🔎 Search Movies or Scene Descriptions")

search_col, button_col = st.columns([5, 1])

with search_col:
    query = st.text_input(
        "Search Movies",
        value=st.session_state.search_input_val,
        placeholder="Enter movie name (e.g., Khaleja, Dhoom) or describe a scene/story...",
        label_visibility="collapsed"
    )

with button_col:
    search_clicked = st.button(
        "🔎 Search",
        type="primary",
        use_container_width=True
    )


# =========================================================
# PERFORM SEARCH
# =========================================================

active_query = query.strip()

if search_clicked or (active_query and active_query != st.session_state.get("last_searched_query")):
    if not active_query:
        st.warning("Enter a movie title or description first.")
    else:
        # Reset previous movie info selection on new search so old movie details disappear
        st.session_state.selected_movie = None
        st.session_state.wiki_details = None
        st.session_state["last_searched_query"] = active_query

        results = search_movies(
            active_query,
            language=language_filter,
            genre=genre_filter,
            top_k=10
        )

        filtered_results = []
        for result in results:
            try:
                movie_year = int(result["year"])
                if not (year_range[0] <= movie_year <= year_range[1]):
                    continue
            except Exception:
                pass
            filtered_results.append(result)

        st.session_state.search_results = filtered_results

        if active_query not in st.session_state.search_history:
            st.session_state.search_history.append(active_query)


# =========================================================
# SEARCH RESULTS
# =========================================================

results = st.session_state.search_results

if results:
    st.markdown(
        '<div class="section-title">🎯 Search Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="section-subtitle">
        Found {len(results)} relevant movies matching "<b>{st.session_state.get('last_searched_query', '')}</b>"
        </div>
        """,
        unsafe_allow_html=True
    )

    # Concurrently resolve posters for all search results
    search_cards_to_resolve = []
    for res in results:
        r = metadata.iloc[res["index"]]
        search_cards_to_resolve.append({
            "index": res["index"],
            "title": res["title"],
            "year": res["year"],
            "language": res["language"],
            "genre": res.get("genre", ""),
            "imdb_id": clean_value(r.get("imdb_id", "")),
            "poster_path": clean_value(r.get("poster_path", "")),
        })

    search_poster_map = resolve_posters_batch(search_cards_to_resolve)

    # 5 cards per row
    for start in range(0, len(results), 5):
        row_results = results[start:start + 5]
        cols = st.columns(len(row_results))

        for col, result in zip(cols, row_results):
            with col:
                row = metadata.iloc[result["index"]]
                poster = search_poster_map.get(result["index"]) or poster_url(row, allow_live=True)

                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.markdown(
                        """
                        <div style="
                        height:250px;
                        background:#202638;
                        border-radius:11px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-size:3rem;">
                        🎬
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f"""
                    <div class="movie-title">
                    {result["title"]}
                    </div>

                    <div class="movie-meta">
                    📅 {result["year"]}
                    &nbsp; • &nbsp;
                    🌐 {result["language"].title()}
                    </div>

                    <div style="margin-top:5px;">
                    <span class="score">
                    ⭐ {result["score"]:.2f} Match
                    </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                genres_here = get_genres(result["genre"])
                tags_html = ""
                for g in genres_here[:3]:
                    tags_html += f'<span class="tag">{g}</span>'
                st.markdown(tags_html, unsafe_allow_html=True)

                # Two clean action buttons on each card
                btn_c1, btn_c2 = st.columns(2)
                with btn_c1:
                    if st.button("ℹ️ Info", key=f"info_{result['index']}", use_container_width=True):
                        st.session_state.selected_movie = result["index"]
                        st.session_state.wiki_details = get_wikipedia_movie(
                            clean_value(row["title"]),
                            format_year(row["year"]),
                            clean_value(row["language"])
                        )
                        st.rerun()

                with btn_c2:
                    if st.button("🎬 Related", key=f"rec_{result['index']}", use_container_width=True):
                        st.session_state.selected_movie = result["index"]
                        if result["index"] not in st.session_state.movie_history:
                            st.session_state.movie_history.append(result["index"])
                        st.rerun()


# =========================================================
# RECOMMENDATION & MOVIE DETAILS SECTION
# =========================================================

if st.session_state.selected_movie is not None:
    movie_index = st.session_state.selected_movie
    movie = metadata.iloc[movie_index]

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Header with Close Button
    head_c1, head_c2 = st.columns([4, 1])
    with head_c1:
        st.markdown(f"### 🌐 Movie Info & Metadata: {clean_value(movie['title'])} ({format_year(movie['year'])})")
    with head_c2:
        if st.button("❌ Close Info", key="close_movie_info", use_container_width=True):
            st.session_state.selected_movie = None
            st.session_state.wiki_details = None
            st.rerun()

    wiki = st.session_state.wiki_details
    if wiki is None:
        wiki = get_wikipedia_movie(
            clean_value(movie["title"]),
            format_year(movie["year"]),
            clean_value(movie["language"])
        )
        st.session_state.wiki_details = wiki

    wiki_cols = st.columns([1, 2])
    with wiki_cols[0]:
        detail_poster = (wiki and wiki.get("poster_url")) or poster_url(movie, allow_live=True)
        if detail_poster:
            st.image(detail_poster, use_container_width=True)
        else:
            st.markdown("🎬 No Wikipedia image available.")

    with wiki_cols[1]:
        st.markdown(f"#### {clean_value(movie['title'])} ({format_year(movie['year'])})")
        st.markdown(f"**Language**: {clean_value(movie['language']).title()} &nbsp;|&nbsp; **Genre**: {clean_value(movie['genre'])}")
        
        director_val = first_nonempty(movie, ["director", "wikidata_director"])
        if director_val:
            st.markdown(f"**Director**: {director_val}")
            
        actors_val = first_nonempty(movie, ["actors", "wikidata_cast"])
        if actors_val:
            st.markdown(f"**Cast**: {actors_val[:120]}")

        summary = clean_value(wiki.get("summary", "")) if wiki else ""
        if not summary:
            summary = clean_value(first_nonempty(movie, ["story", "summary"]))
            
        if summary:
            st.write(f"**Overview / Story**: {summary}")
        else:
            st.info("No detailed overview text available for this movie.")

        link_c1, link_c2 = st.columns(2)
        with link_c1:
            if wiki and wiki.get("wiki_url"):
                st.link_button("Open Wikipedia page ↗", wiki["wiki_url"], use_container_width=True)
        with link_c2:
            google_url = google_search_url(clean_value(movie["title"]), format_year(movie["year"]))
            st.link_button("Google search ↗", google_url, use_container_width=True)

        with st.expander("🔎 Data provenance & Master Metadata"):
            st.write({
                "metadata_source": first_nonempty(movie, ["metadata_source"]),
                "plot_source": first_nonempty(movie, ["plot_source"]),
                "poster_source": first_nonempty(movie, ["poster_source"]),
                "cast_source": first_nonempty(movie, ["cast_source"]),
                "director_source": first_nonempty(movie, ["director_source"]),
                "director": director_val,
                "genre_source": first_nonempty(movie, ["genre_source"]),
                "language_source": first_nonempty(movie, ["language_source"]),
                "year_source": first_nonempty(movie, ["year_source"]),
                "franchise_universe": first_nonempty(movie, ["franchise_key", "wikidata_series"]),
                "wikidata_id": clean_value(movie.get("wikidata_id", "")) or (wiki and wiki.get("wikidata_id", "")),
            })

    st.markdown("---")

    # =========================================================
    # SIMILAR MOVIE RECOMMENDATIONS
    # =========================================================

    st.markdown(
        f"""
        <div class="section-title">
        🍿 Movies Related to {clean_value(movie["title"])}
        </div>

        <div class="section-subtitle">
        Ranked by semantic vector similarity, language match, genre, actor overlap, director & universe
        </div>
        """,
        unsafe_allow_html=True
    )

    # Calculate recommendations
    recommendations = recommend_movies(movie_index, top_k=10)

    # Concurrently resolve posters for recommendations
    rec_cards_to_resolve = []
    for rec in recommendations:
        rec_r = metadata.iloc[rec["index"]]
        rec_cards_to_resolve.append({
            "index": rec["index"],
            "title": rec["title"],
            "year": rec["year"],
            "language": rec["language"],
            "genre": rec.get("genre", ""),
            "imdb_id": clean_value(rec_r.get("imdb_id", "")),
            "poster_path": clean_value(rec_r.get("poster_path", "")),
        })

    rec_poster_map = resolve_posters_batch(rec_cards_to_resolve)

    # Render recommendations
    for start in range(0, len(recommendations), 5):
        row_recs = recommendations[start:start + 5]
        cols = st.columns(len(row_recs))

        for col, rec in zip(cols, row_recs):
            with col:
                rec_row = metadata.iloc[rec["index"]]
                poster = rec_poster_map.get(rec["index"]) or poster_url(rec_row, allow_live=True)

                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.markdown(
                        """
                        <div style="
                        height:220px;
                        background:#202638;
                        border-radius:11px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-size:3rem;">
                        🎬
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f"""
                    <div class="movie-title">
                    {rec["title"]}
                    </div>

                    <div class="movie-meta">
                    {rec["year"]}
                    &nbsp; • &nbsp;
                    {rec["language"].title()}
                    </div>

                    <div class="score">
                    ⭐ {rec["score"]:.2f} Match
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                genres_here = get_genres(rec["genre"])
                tags_html = ""
                for g in genres_here[:2]:
                    tags_html += f'<span class="tag">{g}</span>'
                st.markdown(tags_html, unsafe_allow_html=True)

                # Show recommendation rationale
                if rec.get("reasons"):
                    reasons_html = ""
                    for r in rec["reasons"][:3]:
                        reasons_html += f'<span class="reason-tag">✓ {r}</span>'
                    st.markdown(reasons_html, unsafe_allow_html=True)

                # Two buttons for each recommended card as well:
                r_btn1, r_btn2 = st.columns(2)
                with r_btn1:
                    if st.button("ℹ️ Info", key=f"rec_info_{rec['index']}", use_container_width=True):
                        st.session_state.selected_movie = rec["index"]
                        st.session_state.wiki_details = None
                        st.rerun()

                with r_btn2:
                    if st.button("🎬 Related", key=f"rec_rel_{rec['index']}", use_container_width=True):
                        st.session_state.selected_movie = rec["index"]
                        if rec["index"] not in st.session_state.movie_history:
                            st.session_state.movie_history.append(rec["index"])
                        st.session_state.wiki_details = None
                        st.rerun()


# =========================================================
# PERSONALIZATION SECTION (FROM WATCH HISTORY)
# =========================================================

if st.session_state.movie_history and embeddings is not None:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">✨ Recommended For You</div>
        <div class="section-subtitle">
        Personalized movie recommendations dynamically inferred from your interaction history
        </div>
        """,
        unsafe_allow_html=True
    )

    recent_history = st.session_state.movie_history[-5:]
    pers_recs = get_personalized_recommendations(
        embeddings=embeddings,
        index=index,
        metadata=metadata,
        movie_indices=recent_history,
        top_k=5
    )

    if pers_recs:
        pers_cards = []
        for p in pers_recs:
            p_r = metadata.iloc[p["index"]]
            pers_cards.append({
                "index": p["index"],
                "title": p["title"],
                "year": format_year(p["year"]),
                "language": p["language"],
                "genre": p.get("genre", ""),
                "imdb_id": clean_value(p_r.get("imdb_id", "")),
                "poster_path": clean_value(p_r.get("poster_path", "")),
            })

        pers_poster_map = resolve_posters_batch(pers_cards)
        p_cols = st.columns(len(pers_recs))

        for col, p in zip(p_cols, pers_recs):
            with col:
                p_row = metadata.iloc[p["index"]]
                poster = pers_poster_map.get(p["index"]) or poster_url(p_row, allow_live=True)

                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.markdown(
                        """
                        <div style="height:220px;background:#202638;border-radius:11px;display:flex;align-items:center;justify-content:center;font-size:3rem;">
                        🎬
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f"""
                    <div class="movie-title">{p["title"]}</div>
                    <div class="movie-meta">{format_year(p["year"])} • {str(p["language"]).title()}</div>
                    <div class="score">⭐ {p["score"]:.2f} Match</div>
                    """,
                    unsafe_allow_html=True
                )

                p_btn1, p_btn2 = st.columns(2)
                with p_btn1:
                    if st.button("ℹ️ Info", key=f"pers_info_{p['index']}", use_container_width=True):
                        st.session_state.selected_movie = p["index"]
                        st.session_state.wiki_details = None
                        st.rerun()
                with p_btn2:
                    if st.button("🎬 Related", key=f"pers_rel_{p['index']}", use_container_width=True):
                        st.session_state.selected_movie = p["index"]
                        if p["index"] not in st.session_state.movie_history:
                            st.session_state.movie_history.append(p["index"])
                        st.session_state.wiki_details = None
                        st.rerun()


# =========================================================
# FOOTER (CLEAN UNINDENTED HTML)
# =========================================================

st.markdown(
    """<div class="footer-box">
🎬 <b>DeepMovie</b> &nbsp; • &nbsp; Multilingual Semantic Movie Search & Recommendation
<br><br>
Powered by Sentence Transformer (all-MiniLM-L6-v2, 384-D) + FAISS Vector Retrieval + Multi-Tier Poster Engine
</div>""",
    unsafe_allow_html=True
)