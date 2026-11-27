DeepMovie - Lazy Wikipedia Poster Enrichment

This version keeps poster lookup lightweight:

1. Search results use the local dataset poster first.
2. Then the verified v5 Wikipedia poster cache.
3. Then the local live Wikipedia cache.
4. Only missing posters in SEARCH RESULTS trigger a live Wikipedia lookup.
5. Results are cached, so the same movie is not repeatedly queried.
6. Recommendation/personalization cards do NOT automatically trigger new Wikipedia requests.

This means a search for 10 results can make at most 10 new movie poster lookups, and only for movies that are missing local posters.

Files to copy:
- app.py -> D:\DeepMovie\app.py
- wiki_live.py -> D:\DeepMovie\wiki_live.py

Keep:
D:\DeepMovie\data\indian_movies_wiki_enriched_v5.csv
D:\DeepMovie\data\wiki_live_cache.json

Run:
cd D:\DeepMovie
.\\.venv\\Scripts\\python.exe -m streamlit run app.py
