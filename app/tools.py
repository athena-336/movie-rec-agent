"""Tool interfaces plus a toy in-memory implementation.

Teammates: replace ToyCatalog with the real MovieLens/TMDB + FAISS version.
Keep the method names and return shapes and nothing else needs to change.
All movie data below is for development only; ids are NOT MovieLens ids.
"""
import re


def _m(i, title, year, runtime, genres, overview):
    return {"movie_id": i, "title": title, "year": year, "runtime": runtime,
            "genres": genres, "overview": overview}


MOVIES = [
    _m(1, "Inception", 2010, 148, ["Sci-Fi", "Action"], "A thief enters dreams to plant an idea."),
    _m(2, "Palm Springs", 2020, 90, ["Sci-Fi", "Comedy"], "Two wedding guests are stuck in a time loop."),
    _m(3, "Coherence", 2013, 89, ["Sci-Fi", "Thriller"], "A comet causes strange realities at a dinner party."),
    _m(4, "Source Code", 2011, 93, ["Sci-Fi", "Thriller"], "A soldier relives the same train ride to find a bomber."),
    _m(5, "Interstellar", 2014, 169, ["Sci-Fi", "Drama"], "Explorers travel through a wormhole to save humanity."),
    _m(6, "Paddington 2", 2017, 103, ["Comedy", "Family"], "A polite bear is framed for theft."),
    _m(7, "Edge of Tomorrow", 2014, 113, ["Sci-Fi", "Action"], "A soldier repeats the same battle in a time loop."),
]

WATCHED = {"demo": {1, 4}}


def _words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


class ToyCatalog:
    def __init__(self, movies=MOVIES, watched=WATCHED):
        self.movies = {m["movie_id"]: m for m in movies}
        self.watched = watched

    def search_movies(self, query, k=10):
        """Placeholder for semantic search (word overlap for now)."""
        q = _words(query)

        def score(m):
            return len(q & _words(" ".join([m["title"], m["overview"], *m["genres"]])))

        ranked = sorted(self.movies.values(), key=score, reverse=True)
        return [{"movie_id": m["movie_id"], "title": m["title"]} for m in ranked[:k]]

    def keyword_search(self, query, k=10):
        """Ablation baseline: title match only."""
        q = _words(query)
        hits = [m for m in self.movies.values() if q & _words(m["title"])]
        return [{"movie_id": m["movie_id"], "title": m["title"]} for m in hits[:k]]

    def filter_movies(self, movie_ids, genres=None, max_runtime=None, min_year=None, max_year=None):
        c = {"genres": genres, "max_runtime": max_runtime, "min_year": min_year, "max_year": max_year}
        return [i for i in movie_ids if i in self.movies and not violations(self.movies[i], c)]

    def exclude_watched(self, movie_ids, user_id):
        seen = self.watched.get(user_id, set())
        return [i for i in movie_ids if i not in seen]

    def get_movie_details(self, movie_id):
        return self.movies.get(movie_id, {"error": f"movie_id {movie_id} not in catalog"})


def violations(movie, c):
    """Return the constraints a movie breaks. Missing metadata counts as a violation."""
    out = []
    if c.get("genres"):
        have = {g.lower() for g in movie.get("genres") or []}
        if not all(g.lower() in have for g in c["genres"]):
            out.append("genres")
    runtime, year = movie.get("runtime"), movie.get("year")
    if c.get("max_runtime") is not None and (not runtime or runtime > c["max_runtime"]):
        out.append("max_runtime")
    if c.get("min_year") is not None and (not year or year < c["min_year"]):
        out.append("min_year")
    if c.get("max_year") is not None and (not year or year > c["max_year"]):
        out.append("max_year")
    return out
