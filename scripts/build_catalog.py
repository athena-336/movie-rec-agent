"""Merge MovieLens ml-latest-small with TMDB metadata.

Run from the project root:  python scripts/build_catalog.py [--limit 20]
Needs TMDB_API_KEY. Responses are cached, so re-running resumes where it stopped.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA = Path("data")
CACHE = DATA / "tmdb_cache"


def load_links():
    path = DATA / "ml-latest-small.zip"
    if not path.exists():
        r = requests.get(ML_URL, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        z.extract("ml-latest-small/ratings.csv", DATA)
        text = z.read("ml-latest-small/links.csv").decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def fetch(tmdb_id, key):
    """Return TMDB JSON, or None if unavailable. Never prints the URL (it holds the key)."""
    cached = CACHE / f"{tmdb_id}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            r = requests.get(f"https://api.themoviedb.org/3/movie/{tmdb_id}",
                             params={"api_key": key, "append_to_response": "credits,keywords"},
                             timeout=20)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            cached.write_text(r.text, encoding="utf-8")
            return r.json()
        if r.status_code == 401:
            raise PermissionError("TMDB rejected the key. Check TMDB_API_KEY (v3 API Key).")
        if r.status_code == 404:
            return None
        time.sleep(2 ** attempt)
    return None


def to_record(movie_id, d):
    """movie_id is the MovieLens id, so it joins directly with ratings.csv."""
    year = re.match(r"\d{4}", d.get("release_date") or "")
    credits = d.get("credits") or {}
    return {
        "movie_id": movie_id,
        "tmdb_id": d["id"],
        "title": d.get("title"),
        "year": int(year.group()) if year else None,
        "runtime": d.get("runtime") or None,
        "genres": ["Sci-Fi" if g["name"] == "Science Fiction" else g["name"]
                   for g in d.get("genres", [])],
        "overview": d.get("overview") or "",
        "poster_path": d.get("poster_path") or None,
        "keywords": [k["name"] for k in (d.get("keywords") or {}).get("keywords", [])],
        "cast": [c["name"] for c in credits.get("cast", [])[:5]],
        "director": [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N movies (for a quick test)")
    args = parser.parse_args()
    key = os.getenv("TMDB_API_KEY")
    if not key:
        sys.exit("TMDB_API_KEY is not set")
    CACHE.mkdir(parents=True, exist_ok=True)
    links = load_links()[: args.limit]

    def work(row):
        if not row["tmdbId"]:
            return None
        d = fetch(row["tmdbId"], key)
        return to_record(int(row["movieId"]), d) if d else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = [r for r in pool.map(work, links) if r]

    (DATA / "catalog.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"matched {len(records)}/{len(links)} movies ({len(records) / len(links):.1%})")


if __name__ == "__main__":
    main()
