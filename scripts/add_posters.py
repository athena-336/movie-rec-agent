"""Add poster_path to data/catalog.json from the cached TMDB responses.

Run from the project root:  python scripts/add_posters.py
Needs no API key and no network: it only reads data/tmdb_cache/<tmdb_id>.json,
which scripts/build_catalog.py already saved.
"""
import json
from pathlib import Path

DATA = Path("data")
CACHE = DATA / "tmdb_cache"


def main():
    if not CACHE.exists():
        raise SystemExit("data/tmdb_cache not found. Run scripts/build_catalog.py first.")
    records = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
    found = 0
    for m in records:
        f = CACHE / f"{m['tmdb_id']}.json"
        path = None
        if f.exists():
            path = json.loads(f.read_text(encoding="utf-8")).get("poster_path")
        m["poster_path"] = path
        found += bool(path)
    (DATA / "catalog.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"posters found for {found}/{len(records)} movies")


if __name__ == "__main__":
    main()
