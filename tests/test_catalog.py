import json

import pytest

pytest.importorskip("faiss")
from app.catalog import MovieCatalog  # noqa: E402


def encoder(texts):
    return [[1.0, 0.0] if "space" in t else [0.0, 1.0] for t in texts]


def test_load_and_search(tmp_path):
    base = {"year": 2000, "runtime": 90, "genres": [], "keywords": []}
    (tmp_path / "catalog.json").write_text(json.dumps([
        {**base, "movie_id": 10, "title": "A", "overview": "space"},
        {**base, "movie_id": 20, "title": "B", "overview": "farm"}]))
    (tmp_path / "ml-latest-small").mkdir()
    (tmp_path / "ml-latest-small" / "ratings.csv").write_text("userId,movieId,rating,timestamp\n1,10,5,0\n")
    c = MovieCatalog(tmp_path, encoder)
    assert c.search_movies("space", 1)[0]["movie_id"] == 10
    assert c.exclude_watched([10, 20], "1") == [20]
