DeepMovie completion pack

Implemented/added:
1. Source provenance columns.
2. Wikidata structured enrichment by IMDb ID (resumable, batched).
3. Wikidata series / follows / followed-by relationships.
4. Actor and director overlap in the hybrid recommender.
5. Series/universe relationship bonus in the hybrid recommender.
6. Resumable bulk Wikipedia enrichment with a local cache.
7. Google fallback search link.
8. Optional Google image fallback when GOOGLE_API_KEY + GOOGLE_CSE_ID are configured.
9. Streamlit automatically prefers data/indian_movies_master.csv when it exists, while preserving the same row order as the embedding dataset.

Recommended:
- For a quick test first run the Wikidata script and then Wikipedia with --limit 500.
- Once the output looks good, run the full Wikipedia script without --limit. It resumes from data/wiki_bulk_cache.json.
- The Google image fallback is optional because Google's API requires credentials and billing/quota; without credentials, DeepMovie simply shows a Google search link.

Full run:
    powershell -ExecutionPolicy Bypass -File .\RUN_FULL_ENRICHMENT.ps1

After enrichment:
    .\.venv\Scripts\python.exe -m streamlit run app.py
