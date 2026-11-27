"""Resumable bulk Wikipedia enrichment.

This is deliberately opt-in. It only processes rows that have a Wikipedia
URL/title from Wikidata or the local v5 enrichment, and caches every result.
"""
import argparse, json, time
from pathlib import Path
from urllib.parse import quote
import pandas as pd
import requests

UA = "DeepMovie/1.0 (educational project)"
CACHE = Path("data/wiki_bulk_cache.json")
CACHE.parent.mkdir(parents=True, exist_ok=True)


def clean(x): return "" if pd.isna(x) else str(x).strip()

def summary(title):
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title.replace(" ", "_"), safe="()_-")
    r = requests.get(url, headers={"User-Agent": UA}, timeout=15)
    if r.status_code != 200: return {}
    j = r.json()
    return {"wiki_title": j.get("title", ""), "wiki_summary": j.get("extract", ""),
            "wiki_description": j.get("description", ""),
            "wiki_url": (j.get("content_urls", {}).get("desktop", {}) or {}).get("page", ""),
            "wiki_poster_url": ((j.get("originalimage") or {}).get("source") or (j.get("thumbnail") or {}).get("source") or "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/indian_movies_wikidata_enriched.csv")
    ap.add_argument("--output", default="data/indian_movies_wikipedia_enriched.csv")
    ap.add_argument("--sleep", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all missing rows")
    args = ap.parse_args()
    df = pd.read_csv(args.input, low_memory=False)
    try: cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception: cache = {}
    for c in ["wiki_title","wiki_summary","wiki_description","wiki_url","wiki_poster_url"]:
        if c not in df: df[c] = ""

    jobs=[]
    for i,row in df.iterrows():
        title = clean(row.get("wiki_title")) or clean(row.get("wikidata_label")) or clean(row.get("title"))
        if not title: continue
        key = f"{title}|{clean(row.get('year'))}|{clean(row.get('language'))}"
        if key not in cache or not (cache[key].get("wiki_summary") or cache[key].get("wiki_poster_url")):
            jobs.append((i,key,title))
    if args.limit: jobs = jobs[:args.limit]
    print(f"Rows: {len(df):,} | jobs: {len(jobs):,} | cached: {len(cache):,}")

    for n,(i,key,title) in enumerate(jobs,1):
        try: cache[key] = summary(title)
        except Exception as e: cache[key] = {"error": str(e)}
        if cache[key].get("wiki_summary") or cache[key].get("wiki_poster_url"):
            for k,v in cache[key].items():
                if k in df.columns and v: df.at[i,k]=v
        if n % 25 == 0: CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(args.sleep)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(args.output, index=False)
    print("Saved:", args.output)

if __name__ == "__main__": main()
