"""Lets the agent run on any OpenAI-compatible API (Gemini, Groq, OpenRouter, ...).

The agent talks to `client.messages.create(...)` in Anthropic's format. This adapter
exposes the same call, translates it to chat.completions and translates the reply back,
so agent.py does not change. Enable with LLM_PROVIDER=openai; the OpenAI SDK reads
OPENAI_API_KEY and OPENAI_BASE_URL from the environment.
"""
import json
from types import SimpleNamespace


def _to_openai_messages(system, messages):
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        content = m["content"]
        if m["role"] == "assistant" and not isinstance(content, str):
            text = "".join(b.text for b in content if b.type == "text")
            calls = []
            for b in content:
                if b.type == "tool_use":
                    # raw keeps provider extras such as Gemini's thought signatures
                    call = dict(getattr(b, "raw", None) or {})
                    call.update(id=b.id, type="function",
                                function={"name": b.name, "arguments": json.dumps(b.input)})
                    calls.append(call)
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif m["role"] == "user" and not isinstance(content, str):
            for r in content:
                out.append({"role": "tool", "tool_call_id": r["tool_use_id"], "content": r["content"]})
        else:
            out.append({"role": m["role"], "content": content})
    return out


def _to_openai_tools(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}} for t in tools]


def _to_anthropic_content(message):
    blocks = []
    if message.content:
        blocks.append(SimpleNamespace(type="text", text=message.content))
    for tc in message.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        blocks.append(SimpleNamespace(type="tool_use", id=tc.id, name=tc.function.name, input=args,
                                      raw=tc.model_dump(exclude_none=True)))
    return blocks


class _Messages:
    def __init__(self, client):
        self.client = client

    def create(self, model, max_tokens, system, messages, tools=None, tool_choice=None):
        kwargs = {}
        if tools:
            kwargs["tools"] = _to_openai_tools(tools)
        if tool_choice and tool_choice.get("type") == "tool":
            kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_choice["name"]}}
        resp = self.client.chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=_to_openai_messages(system, messages), **kwargs)
        return SimpleNamespace(content=_to_anthropic_content(resp.choices[0].message))


class OpenAICompat:
    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.messages = _Messages(client)
