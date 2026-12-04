"""Off-the-shelf LLM without tools."""
import json
import re

from app.agent import MODEL


def ask(client, prompt, max_tokens=4000):
    resp = client.messages.create(model=MODEL, max_tokens=max_tokens,
                                  messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in resp.content if b.type == "text")


def parse_list(text):
    """Last JSON array in the reply. Raises if there is none, so the case can be retried."""
    decoder, found = json.JSONDecoder(), None
    end = 0
    for match in re.finditer(r"\[", text):
        if match.start() < end:
            continue
        try:
            value, end = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        found = value
    if not isinstance(found, list):
        raise ValueError("no JSON list in model reply")
    return found


def _norm(title):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(\d{4}\)", "", title.lower()))


def match_titles(entries, catalog):
    """Map free-text titles to catalog ids; unknown titles get movie_id None."""
    index = {}
    for m in catalog.movies.values():
        index.setdefault(_norm(m["title"] or ""), []).append(m)
    picks = []
    for e in entries:
        title = e.get("title", "") if isinstance(e, dict) else str(e)
        year = e.get("year") if isinstance(e, dict) else None
        hits = index.get(_norm(title), [])
        best = next((m for m in hits if m["year"] == year), hits[0] if hits else None)
        picks.append({"movie_id": best["movie_id"] if best else None, "title": title})
    return picks


def recommend(client, catalog, request, n):
    prompt = (f"Recommend {n} movies for this request: {request}\n"
              'Reply with only a JSON array like [{"title": "...", "year": 1999}].')
    return match_titles(parse_list(ask(client, prompt))[:n], catalog)
