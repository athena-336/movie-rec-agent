from types import SimpleNamespace as NS

from app.tools import ToyCatalog
from baselines.cf import ItemCF
from baselines.llm import match_titles, parse_list
from eval.metrics import ndcg, recall
from eval.rank import llm_rank
from eval.redial import guess_constraints
from eval.split import make_split


def test_metrics():
    assert ndcg([1, 2], {1}) == 1.0
    assert recall([1, 2], {2, 3}) == 0.5


def test_cf_prefers_co_liked():
    cf = ItemCF({"a": {1, 2}, "b": {1, 2}, "c": {3}}, [1, 2, 3])
    assert cf.rank({1}, [3, 2]) == [2, 3]


def test_split_hides_held_out():
    ratings = {"1": [(t, t, 5.0) for t in range(1, 13)]}
    cases, liked, watched = make_split(ratings, set(range(1, 200)))
    held = set(cases[0]["held"])
    assert held == {8, 9, 10, 11, 12}
    assert not held & (liked["1"] | watched["1"])
    assert len(cases[0]["candidates"]) == 104


def test_parse_and_match():
    picks = match_titles(parse_list('ok [{"title": "Coherence", "year": 2013}, "Nope"]'), ToyCatalog())
    assert [p["movie_id"] for p in picks] == [3, None]


def test_rank_drops_invalid_ids():
    reply = NS(content=[NS(type="text", text="[2, 2, 99, 3]")])
    client = NS(messages=NS(create=lambda **kw: reply))
    case = {"history": [1], "candidates": [2, 3]}
    assert llm_rank(client, ToyCatalog(), case, details=True) == [2, 3]


def test_guess_constraints():
    assert guess_constraints("I want a horror movie from the 80s") == {
        "genres": ["Horror"], "min_year": 1980, "max_year": 1989}
    assert guess_constraints("I don't like horror") is None
    assert guess_constraints("hi there") is None
