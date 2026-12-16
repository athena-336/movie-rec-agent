import json
from types import SimpleNamespace as NS

from app.agent import recommend
from app.llm_openai import OpenAICompat, _to_openai_messages
from app.tools import ToyCatalog


def _call(id, name, args):
    return NS(id=id, function=NS(name=name, arguments=json.dumps(args)),
              model_dump=lambda exclude_none=True: {"id": id, "type": "function", "extra_content": {"sig": "x"}})


class FakeOpenAI:
    """Replays a scripted conversation and records what it was sent."""

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        return NS(choices=[NS(message=self.replies.pop(0))])


def test_agent_runs_through_adapter_and_keeps_tool_call_extras():
    fake = FakeOpenAI([
        NS(content=None, tool_calls=[_call("c1", "set_constraints", {"genres": ["Comedy"]})]),
        NS(content=None, tool_calls=[_call("c2", "search_movies", {"query": "time loop"})]),
        NS(content=None, tool_calls=[_call("c3", "submit_recommendations",
                                           {"recommendations": [{"movie_id": 2, "explanation": "fun"}]})]),
    ])
    out = recommend(OpenAICompat(fake), ToyCatalog(), "a funny time loop movie", None, 1)
    assert out["constraints"] == {"genres": ["Comedy"]}
    assert [t["tool"] for t in out["trace"]] == ["search_movies", "submit_recommendations"]
    # second agent call must send the assistant tool call back with its extras, then a tool result
    msgs = fake.sent[2]["messages"]
    assistant = next(m for m in msgs if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"] == {"sig": "x"}
    assert any(m["role"] == "tool" and m["tool_call_id"] == "c2" for m in msgs)


def test_forced_tool_choice_and_system_prompt_are_translated():
    fake = FakeOpenAI([NS(content=None, tool_calls=[_call("c1", "set_constraints", {})])])
    OpenAICompat(fake).messages.create(
        model="m", max_tokens=5, system="sys", tools=[{"name": "set_constraints", "input_schema": {}}],
        tool_choice={"type": "tool", "name": "set_constraints"}, messages=[{"role": "user", "content": "hi"}])
    sent = fake.sent[0]
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "set_constraints"}}
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
