"""Draft the request test set from ReDial (CC BY 4.0, Li et al. 2018).

Usage: python -m eval.redial path/to/folder_with_jsonl [-n 100]

The constraints are guessed by keyword rules. A person MUST check every line,
fix it, and set "verified": true before the results mean anything.
"""
import argparse
import json
import random
import re
from pathlib import Path

GENRES = {
    r"comed(y|ies)": "Comedy", r"horror": "Horror", r"action": "Action",
    r"romance|romantic": "Romance", r"thrillers?": "Thriller", r"animated|animation": "Animation",
    r"documentar(y|ies)": "Documentary", r"sci-?fi|science fiction": "Sci-Fi",
    r"westerns?": "Western", r"myster(y|ies)": "Mystery", r"fantasy": "Fantasy",
    r"dramas?": "Drama", r"crime": "Crime", r"family": "Family",
}
NEGATION = re.compile(r"\b(not|no|don'?t|dont|hate|dislike|except|without|but)\b", re.I)


def seeker_text(conv, turns=3):
    names = conv.get("movieMentions") or {}
    seeker = conv["initiatorWorkerId"]
    texts = [m["text"] for m in conv["messages"] if m["senderWorkerId"] == seeker][:turns]
    return re.sub(r"@(\d+)", lambda m: (names.get(m.group(1)) or "a movie").strip(),
                  " ".join(texts)).strip()


def guess_constraints(text):
    """Return constraints, or None when nothing explicit or too ambiguous."""
    plain = re.sub(r"[^.!?]*\(\d{4}\)", " ", text)  # ignore words inside movie titles
    if NEGATION.search(plain):
        return None
    genres = [g for pattern, g in GENRES.items() if re.search(rf"\b({pattern})\b", plain, re.I)]
    if len(genres) > 1 and set(genres) != {"Comedy", "Romance"}:
        return None
    out = {"genres": genres} if genres else {}
    decade = re.search(r"\b(?:19)?([5-9]0)'?s\b", plain)
    if decade:
        start = 1900 + int(decade.group(1))
        out.update(min_year=start, max_year=start + 9)
    return out or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("--out", default="eval/requests.jsonl")
    args = parser.parse_args()
    found, seen = [], set()
    with open(Path(args.folder) / "test_data.jsonl", encoding="utf-8") as f:
        for line in f:
            conv = json.loads(line)
            text = seeker_text(conv)
            constraints = guess_constraints(text)
            if constraints and text.lower() not in seen:
                seen.add(text.lower())
                found.append((str(conv["conversationId"]), text, constraints))
    chosen = random.Random(0).sample(found, min(args.n, len(found)))
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (cid, text, constraints) in enumerate(chosen):
            # user profile is simulated: ReDial users are not MovieLens users
            f.write(json.dumps({"id": cid, "request": text, "constraints": constraints,
                                "user_id": str(i + 1), "verified": False}) + "\n")
    print(f"{len(found)} candidate conversations, wrote {len(chosen)} to {args.out}")


if __name__ == "__main__":
    main()
