"""Run the comparisons. Finished cases are saved, so re-running resumes.

  python -m eval.run ranking  --systems cf                 # no LLM needed
  python -m eval.run ranking  --systems cf llm agent --limit 5
  python -m eval.run requests --limit 5 --allow-unverified  # includes the ablations
"""
import argparse
import json
import re
import sys
from pathlib import Path

from anthropic import Anthropic

from app.agent import MODEL, Config, recommend
from app.catalog import load_catalog
from app.validator import validate
from baselines import llm
from baselines.cf import ItemCF
from eval.metrics import ndcg, recall
from eval.rank import llm_rank
from eval.split import load_ratings, make_split

N = 3
AGENTS = {
    "agent": Config(),
    "agent_no_semantic": Config(semantic_search=False),
    "agent_no_personalization": Config(personalization=False),
    "agent_no_validator": Config(validator=False),
}
DEFAULT = {"ranking": ["cf", "llm", "agent"], "requests": ["cf", "llm", *AGENTS]}


def load_cases(path, allow_unverified):
    with open(path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    unverified = sum(not c.get("verified") for c in cases)
    if unverified and not allow_unverified:
        sys.exit(f"{unverified} requests are not verified. Check them first, or use "
                 "--allow-unverified for a trial run only.")
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["ranking", "requests"])
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--requests", default="eval/requests.jsonl")
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    systems = args.systems or DEFAULT[args.task]
    unknown = set(systems) - set(DEFAULT[args.task])
    if unknown:
        sys.exit(f"unknown systems for {args.task}: {sorted(unknown)}")

    catalog = load_catalog()
    ratings = load_ratings()
    client = None if systems == ["cf"] else Anthropic()
    if args.task == "ranking":
        cases, liked, watched = make_split(ratings, set(catalog.movies))
        catalog.watched = watched  # held-out movies must look unseen
    else:
        cases = load_cases(args.requests, args.allow_unverified)
        liked = {u: {m for _, m, s in rows if s >= 4} for u, rows in ratings.items()}
    cases = cases[: args.limit]
    cf = ItemCF(liked, catalog.movies) if "cf" in systems else None

    tag = "none" if client is None else re.sub(r"\W+", "-", MODEL)
    path = Path("results") / f"{args.task}_{tag}.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["system"], row["id"]] = row["output"]

    def run(system, case):
        if args.task == "ranking":
            if system == "cf":
                return cf.rank(liked[case["user_id"]], case["candidates"])[:10]
            return llm_rank(client, catalog, case, details=system == "agent")
        if system == "cf":  # ignores the request: history only
            seen = catalog.watched.get(case["user_id"], set())
            ranked = cf.rank(liked[case["user_id"]], set(catalog.movies) - seen)
            return [{"movie_id": m} for m in ranked[:N]]
        if system == "llm":
            return llm.recommend(client, catalog, case["request"], N)
        return recommend(client, catalog, case["request"], case["user_id"], N,
                         case["constraints"], AGENTS[system])["recommendations"]

    for system in systems:
        for i, case in enumerate(cases, 1):
            if (system, case["id"]) in done:
                continue
            try:
                output = run(system, case)
            except Exception as e:  # keep the long run going; failed cases are retried next time
                print(f"{system} {case['id']}: {type(e).__name__}: {str(e)[:200]}")
                continue
            done[system, case["id"]] = output
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"system": system, "id": case["id"], "output": output}) + "\n")
            print(f"{system} {i}/{len(cases)}", flush=True)

    print(f"\n{args.task} ({tag}), saved in {path}")
    for system in systems:
        rows = [(c, done[system, c["id"]]) for c in cases if (system, c["id"]) in done]
        if not rows:
            print(f"{system:26s} no results")
            continue
        if args.task == "ranking":
            a = sum(ndcg(o, set(c["held"])) for c, o in rows) / len(rows)
            b = sum(recall(o, set(c["held"])) for c, o in rows) / len(rows)
            print(f"{system:26s} NDCG@10={a:.3f} Recall@10={b:.3f} cases={len(rows)}/{len(cases)}")
        else:
            returned = sum(len(o) for _, o in rows)
            ok = sum(len(validate(o, catalog, c["constraints"], c["user_id"])[0]) for c, o in rows)
            print(f"{system:26s} valid_share={ok / returned if returned else 0:.3f} "
                  f"fill_rate={returned / (N * len(rows)):.3f} cases={len(rows)}/{len(cases)}")


if __name__ == "__main__":
    main()
