"""Hold-out split for the ranking task."""
import csv
import random
from pathlib import Path


def load_ratings(data_dir="data"):
    users = {}
    with open(Path(data_dir) / "ml-latest-small" / "ratings.csv", newline="") as f:
        for r in csv.DictReader(f):
            users.setdefault(r["userId"], []).append(
                (int(r["timestamp"]), int(r["movieId"]), float(r["rating"])))
    return users


def make_split(ratings, items, n_users=50, n_held=5, n_unseen=99, seed=0):
    """Hold out each sampled user's latest liked movies (rating >= 4).

    Returns (cases, liked, watched). liked and watched exclude held-out movies.
    """
    rng = random.Random(seed)
    liked, watched = {}, {}
    for u, rows in ratings.items():
        rows = sorted(rows)
        watched[u] = {m for _, m, _ in rows if m in items}
        liked[u] = [m for _, m, s in rows if s >= 4 and m in items]
    eligible = sorted((u for u in liked if len(liked[u]) >= 2 * n_held), key=int)
    cases = []
    for u in sorted(rng.sample(eligible, min(n_users, len(eligible))), key=int):
        held = liked[u][-n_held:]
        unseen = rng.sample(sorted(items - watched[u]), n_unseen)
        candidates = held + unseen
        rng.shuffle(candidates)
        liked[u] = liked[u][:-n_held]
        watched[u] = watched[u] - set(held)
        cases.append({"id": u, "user_id": u, "held": held, "candidates": candidates,
                      "history": liked[u][-20:]})
    return cases, {u: set(v) for u, v in liked.items()}, watched
