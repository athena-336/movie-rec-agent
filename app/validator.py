"""Rule-based check of the agent's picks. No LLM involved."""
from .tools import violations


def validate(picks, catalog, constraints, user_id=None):
    """Split picks into (valid, rejected)."""
    valid, rejected, used = [], [], set()
    seen = catalog.watched.get(user_id, set())
    for pick in picks:
        mid = pick.get("movie_id")
        movie = catalog.movies.get(mid)
        if movie is None:
            reasons = ["not_in_catalog"]
        else:
            reasons = violations(movie, constraints)
            if mid in seen:
                reasons.append("already_watched")
            if mid in used:
                reasons.append("duplicate")
        if reasons:
            rejected.append({"movie_id": mid, "reasons": reasons})
        else:
            used.add(mid)
            valid.append({**pick, "title": movie["title"]})
    return valid, rejected
