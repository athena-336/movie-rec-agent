"""Rank a fixed candidate set. This is a single LLM call, not the ReAct loop.

no-tool LLM sees titles only; the agent's rank mode also sees catalog details.
"""
from baselines.llm import ask, parse_list


def _line(m, details):
    base = f"{m['movie_id']}: {m['title']} ({m['year']})"
    if details:
        base += f" | {', '.join(m['genres'])} | {m['overview'][:100]}"
    return base


def llm_rank(client, catalog, case, details):
    movies = catalog.movies
    history = "; ".join(movies[m]["title"] for m in case["history"])
    listing = "\n".join(_line(movies[m], details) for m in case["candidates"])
    prompt = (f"A user liked these movies: {history}\n\nCandidates (id: title):\n{listing}\n\n"
              "Pick the 10 candidates the user is most likely to enjoy, best first. "
              "Reply with only a JSON array of 10 ids.")
    allowed, ranked = set(case["candidates"]), []
    for value in parse_list(ask(client, prompt, max_tokens=8000)):
        # drop ids that are not candidates, and repeats
        if isinstance(value, int) and value in allowed and value not in ranked:
            ranked.append(value)
    return ranked[:10]
