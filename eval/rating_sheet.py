"""Make a blind human-rating sheet from request results.

Usage: python -m eval.rating_sheet results/requests_MODEL.jsonl
Writes rating_sheet.csv (give to raters) and rating_key.csv (do not show raters).
"""
import csv
import json
import random
import sys

from app.catalog import load_catalog

SYSTEMS = ["cf", "llm", "agent"]


def main(path):
    movies = load_catalog().movies
    with open("eval/requests.jsonl", encoding="utf-8") as f:
        requests = {c["id"]: c["request"] for c in map(json.loads, f)}
    with open(path, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["system"] in SYSTEMS]
    random.Random(0).shuffle(rows)
    with open("results/rating_sheet.csv", "w", newline="", encoding="utf-8") as sheet, \
         open("results/rating_key.csv", "w", newline="", encoding="utf-8") as key:
        s, k = csv.writer(sheet), csv.writer(key)
        s.writerow(["item", "request", "movies", "explanations", "relevance_1to5", "explanation_1to5"])
        k.writerow(["item", "system", "request_id"])
        for i, r in enumerate(rows, 1):
            titles = [(movies.get(p.get("movie_id")) or {}).get("title") or p.get("title", "?")
                      for p in r["output"]]
            why = [p["explanation"] for p in r["output"] if p.get("explanation")]
            s.writerow([i, requests[r["id"]], "; ".join(titles), " | ".join(why), "", ""])
            k.writerow([i, r["system"], r["id"]])
    print(f"{len(rows)} items written to results/rating_sheet.csv")


if __name__ == "__main__":
    main(sys.argv[1])
