"""Real catalog: data/catalog.json + MovieLens ratings + FAISS semantic search."""
import csv
import json
from pathlib import Path

import numpy as np

from .tools import ToyCatalog

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _default_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


def _text(m):
    return f"{m['title']}. {m['overview']} Genres: {', '.join(m['genres'])}. " \
           f"Keywords: {', '.join(m.get('keywords', []))}"


class MovieCatalog(ToyCatalog):
    """Same interface as ToyCatalog; only data loading and search differ."""

    def __init__(self, data_dir="data", encoder=None):
        data = Path(data_dir)
        records = json.loads((data / "catalog.json").read_text(encoding="utf-8"))
        watched = {}
        with open(data / "ml-latest-small" / "ratings.csv", newline="") as f:
            for row in csv.DictReader(f):
                # "watched" means rated in MovieLens
                watched.setdefault(row["userId"], set()).add(int(row["movieId"]))
        super().__init__(records, watched)

        self.encoder = encoder
        self.data = data
        self.ids = [m["movie_id"] for m in records]
        self.index = None  # built on first search, so non-search tasks need no model

    def build_index(self):
        import faiss

        self.encoder = self.encoder or _default_encoder()
        # embeddings are cached; delete the file after rebuilding the catalog
        cache = self.data / "embeddings.npy"
        vectors = np.load(cache) if cache.exists() else None
        if vectors is None or len(vectors) != len(self.ids):
            texts = [_text(m) for m in self.movies.values()]
            vectors = np.asarray(self.encoder(texts), dtype="float32")
            np.save(cache, vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search_movies(self, query, k=10):
        k = max(1, min(k, len(self.ids)))
        if self.index is None:
            self.build_index()
        vector = np.asarray(self.encoder([query]), dtype="float32")
        _, rows = self.index.search(vector, k)
        return [{"movie_id": self.ids[i], "title": self.movies[self.ids[i]]["title"]}
                for i in rows[0] if i >= 0]


def load_catalog(data_dir="data"):
    if (Path(data_dir) / "catalog.json").exists():
        return MovieCatalog(data_dir)
    print("WARNING: data/catalog.json not found, using the 7-movie toy catalog")
    return ToyCatalog()
