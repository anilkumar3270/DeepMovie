"""Resumable Wikidata enrichment for DeepMovie.

Uses IMDb IDs to resolve Wikidata entities in batches, then extracts
structured metadata: language, genre, director, cast, series, follows,
followed-by, publication date, and English Wikipedia sitelink.

Run from the DeepMovie project root:
    python src_wikidata_enrichment.py --input data/indian_movies_clean.csv
"""
import argparse, json, time
from pathlib import Path
import pandas as pd
import requests

API = "https://www.wikidata.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
UA = "DeepMovie/1.0 (educational project)"


def clean(x):
    return "" if pd.isna(x) else str(x).strip()


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i:i+n]


def sparql_imdb_map(imdb_ids):
    if not imdb_ids:
        return {}
    values = " ".join(json.dumps(x) for x in imdb_ids)
    query = f"""
    SELECT ?item ?imdb WHERE {{
      VALUES ?imdb {{ {values} }}
      ?item wdt:P345 ?imdb .
    }}
    """
    r = requests.get(SPARQL, params={"query": query, "format": "json"},
                     headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    out = {}
    for b in r.json()["results"]["bindings"]:
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        imdb = b["imdb"]["value"]
        out[imdb] = qid
    return out


def wbgetentities(qids):
    if not qids:
        return {}
    r = requests.get(API, params={
        "action":"wbgetentities", "format":"json", "ids":"|".join(qids),
        "props":"claims|labels|sitelinks", "languages":"en"
    }, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.json().get("entities", {})


def entity_id(claim):
    try:
        return claim["mainsnak"]["datavalue"]["value"]["id"]
    except Exception:
        return ""


def time_value(claim):
    try:
        return claim["mainsnak"]["datavalue"]["value"]["time"].lstrip("+").split("T")[0]
    except Exception:
        return ""


def labels_for(ids):
    entities = wbgetentities(list(dict.fromkeys(x for x in ids if x)))
    return {qid: entities.get(qid, {}).get("labels", {}).get("en", {}).get("value", "") for qid in ids}


def extract(entity):
    claims = entity.get("claims", {})
    ids = []
    for prop in ("P136", "P57", "P161", "P179", "P155", "P156", "P364"):
        ids.extend(entity_id(c) for c in claims.get(prop, []))
    labels = labels_for(ids)

    def many(prop):
        return [labels.get(entity_id(c), "") for c in claims.get(prop, []) if entity_id(c)]

    sitelinks = entity.get("sitelinks", {})
    enwiki = sitelinks.get("enwiki", {}).get("title", "")
    qid = entity.get("id", "")
    return {
        "wikidata_id": qid,
        "wikidata_label": entity.get("labels", {}).get("en", {}).get("value", ""),
        "wikidata_year": time_value(claims.get("P577", [{}])[0]) if claims.get("P577") else "",
        "wikidata_language": ", ".join(x for x in labels.get(entity_id(claims.get("P364", [{}])[0]), "" ).split("|") if x) if claims.get("P364") else "",
        "wikidata_genre": ", ".join(x for x in many("P136") if x),
        "wikidata_director": ", ".join(x for x in many("P57") if x),
        "wikidata_cast": ", ".join(x for x in many("P161") if x),
        "wikidata_series_id": ", ".join(entity_id(c) for c in claims.get("P179", []) if entity_id(c)),
        "wikidata_series": ", ".join(x for x in many("P179") if x),
        "wikidata_follows_id": ", ".join(entity_id(c) for c in claims.get("P155", []) if entity_id(c)),
        "wikidata_followed_by_id": ", ".join(entity_id(c) for c in claims.get("P156", []) if entity_id(c)),
        "wikipedia_url": f"https://en.wikipedia.org/wiki/{enwiki.replace(' ', '_')}" if enwiki else "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/indian_movies_clean.csv")
    ap.add_argument("--output", default="data/indian_movies_wikidata_enriched.csv")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    if "imdb_id" not in df.columns:
        raise SystemExit("Input must contain imdb_id")
    for c in ["wikidata_id","wikidata_label","wikidata_year","wikidata_language","wikidata_genre","wikidata_director","wikidata_cast","wikidata_series_id","wikidata_series","wikidata_follows_id","wikidata_followed_by_id","wikipedia_url"]:
        if c not in df.columns: df[c] = ""

    cache_path = Path("data/wikidata_enrichment_cache.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try: cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception: cache = {}

    imdbs = [clean(x) for x in df["imdb_id"] if clean(x).startswith("tt")]
    missing = [x for x in dict.fromkeys(imdbs) if x not in cache]
    print(f"Movies: {len(df):,} | cached: {len(imdbs)-len(missing):,} | to resolve: {len(missing):,}")

    for batch in chunks(missing, args.batch_size):
        try:
            idmap = sparql_imdb_map(batch)
            qids = list(idmap.values())
            entities = wbgetentities(qids)
            for imdb, qid in idmap.items():
                ent = entities.get(qid, {})
                cache[imdb] = extract(ent) if ent else {"wikidata_id": qid}
        except Exception as e:
            print("Batch error:", e)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(args.sleep)

    for i, row in df.iterrows():
        imdb = clean(row.get("imdb_id"))
        item = cache.get(imdb, {})
        for k, v in item.items():
            if v:
                df.at[i, k] = v

    df.to_csv(args.output, index=False)
    print("Saved:", args.output)

if __name__ == "__main__":
    main()
