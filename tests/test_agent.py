"""Offline tests with a scripted fake LLM (no API key needed)."""
from types import SimpleNamespace as NS

from app.agent import Config, recommend, run_tool
from app.tools import ToyCatalog
from app.validator import validate


def call(name, args):
    return NS(content=[NS(type="tool_use", id="t1", name=name, input=args)])


def submit(*ids):
    return call("submit_recommendations",
                {"recommendations": [{"movie_id": i, "explanation": "x"} for i in ids]})


class FakeClient:
    def __init__(self, *responses):
        queue = list(responses)
        self.messages = NS(create=lambda **kw: queue.pop(0))


def test_validator_reasons():
    valid, rejected = validate([{"movie_id": i} for i in (2, 2, 5, 1, 99)],
                               ToyCatalog(), {"max_runtime": 120}, "demo")
    assert [v["movie_id"] for v in valid] == [2]
    assert rejected[0]["reasons"] == ["duplicate"]
    assert rejected[1]["reasons"] == ["max_runtime"]
    assert rejected[2]["reasons"] == ["max_runtime", "already_watched"]
    assert rejected[3]["reasons"] == ["not_in_catalog"]


def test_agent_retries_after_rejection():
    client = FakeClient(call("search_movies", {"query": "time loop"}), submit(5), submit(2))
    out = recommend(client, ToyCatalog(), "short sci-fi", "demo", constraints={"max_runtime": 120})
    assert [r["movie_id"] for r in out["recommendations"]] == [2]
    assert len(out["trace"]) == 3


def test_validator_off_keeps_bad_pick():
    out = recommend(FakeClient(submit(5)), ToyCatalog(), "x",
                    constraints={"max_runtime": 120}, config=Config(validator=False))
    assert [r["movie_id"] for r in out["recommendations"]] == [5]


def test_search_skips_watched_only_with_personalization():
    def ids(config):
        hits = run_tool("search_movies", {"query": "time loop", "k": 5}, ToyCatalog(), config, "demo")
        return {h["movie_id"] for h in hits}

    assert not ids(Config()) & {1, 4}
    assert {1, 4} <= ids(Config(personalization=False))


def test_last_steps_only_offer_submit():
    offered = []
    queue = [call("get_movie_details", {"movie_id": 2})] * 2 + [submit(2)]

    def create(**kw):
        offered.append([t["name"] for t in kw["tools"]])
        return queue.pop(0)

    out = recommend(NS(messages=NS(create=create)), ToyCatalog(), "x",
                    constraints={}, config=Config(max_steps=4))
    assert offered[-1] == ["submit_recommendations"]
    assert [r["movie_id"] for r in out["recommendations"]] == [2]
