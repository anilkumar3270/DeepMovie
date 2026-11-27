# Run from D:\DeepMovie (or the project root)
# This pipeline is resumable through JSON caches.

$PY = ".\.venv\Scripts\python.exe"

Write-Host "[1/3] Wikidata structured enrichment..." -ForegroundColor Cyan
& $PY src_wikidata_enrichment.py `
  --input data\indian_movies_clean.csv `
  --output data\indian_movies_wikidata_enriched.csv `
  --batch-size 50 `
  --sleep 0.5

Write-Host "[2/3] Wikipedia bulk enrichment..." -ForegroundColor Cyan
& $PY src_bulk_wikipedia.py `
  --input data\indian_movies_wikidata_enriched.csv `
  --output data\indian_movies_wikipedia_enriched.csv `
  --sleep 0.8

Write-Host "[3/3] Provenance master dataset..." -ForegroundColor Cyan
& $PY src_provenance.py `
  --input data\indian_movies_wikipedia_enriched.csv `
  --output data\indian_movies_master.csv

Write-Host "DONE: data\indian_movies_master.csv" -ForegroundColor Green
