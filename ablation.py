"""Run the ablation study.

Usage: python ablation.py requests.jsonl
Each line: {"request": "...", "user_id": "demo", "constraints": {"max_runtime": 120}}
constraints must be hand labelled so every variant is scored against the same truth.
"""
import json
import sys

from anthropic import Anthropic

from app.agent import Config, recommend
from app.catalog import load_catalog
from app.validator import validate

VARIANTS = {
    "full": Config(),
    "no_semantic": Config(semantic_search=False),
    "no_personalization": Config(personalization=False),
    "no_validator": Config(validator=False),
}


def main(path, n=3):
    client, catalog = Anthropic(), load_catalog()
    with open(path) as f:
        cases = [json.loads(line) for line in f if line.strip()]
    for name, config in VARIANTS.items():
        ok = returned = 0
        for case in cases:
            out = recommend(client, catalog, case["request"], case.get("user_id"), n,
                            case["constraints"], config)
            picks = out["recommendations"]
            # score all variants with the same independent check
            valid, _ = validate(picks, catalog, case["constraints"], case.get("user_id"))
            ok += len(valid)
            returned += len(picks)
        precision = ok / returned if returned else 0.0
        fill = returned / (n * len(cases))
        print(f"{name:20s} valid_share={precision:.3f} fill_rate={fill:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
