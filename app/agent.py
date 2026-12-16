"""ReAct-style tool-calling agent with ablation flags."""
import json
import os
from dataclasses import dataclass

from .validator import validate

MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")


@dataclass
class Config:
    semantic_search: bool = True
    personalization: bool = True
    validator: bool = True
    max_steps: int = 16


def _tool(name, description, properties, required):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": required}}


INT, STR = {"type": "integer"}, {"type": "string"}
IDS = {"type": "array", "items": INT}
CONSTRAINT_PROPS = {
    "genres": {"type": "array", "items": STR, "description": "Genres the movie must ALL have, using TMDB names: Action, Adventure, "
               "Animation, Comedy, Crime, Documentary, Drama, Family, Fantasy, History, Horror, "
               "Music, Mystery, Romance, Sci-Fi, TV Movie, Thriller, War, Western"},
    "max_runtime": {**INT, "description": "Maximum minutes, inclusive"},
    "min_year": INT,
    "max_year": INT,
}

CONSTRAINT_TOOL = _tool(
    "set_constraints",
    "Record only the hard constraints the user explicitly stated. Leave others out.",
    CONSTRAINT_PROPS, [])

SUBMIT = _tool(
    "submit_recommendations", "Give the final answer.",
    {"recommendations": {"type": "array", "items": {
        "type": "object",
        "properties": {"movie_id": INT, "explanation": STR},
        "required": ["movie_id", "explanation"]}}},
    ["recommendations"])


def build_tools(config):
    tools = [
        _tool("search_movies", "Search the catalog by description.", {"query": STR, "k": INT}, ["query"]),
        _tool("filter_movies", "Keep only ids meeting the constraints.",
              {"movie_ids": IDS, **CONSTRAINT_PROPS}, ["movie_ids"]),
        _tool("get_movie_details", "Get metadata for one movie.", {"movie_id": INT}, ["movie_id"]),
        SUBMIT,
    ]
    if config.personalization:
        tools.append(_tool("exclude_watched", "Remove movies this user has seen.",
                           {"movie_ids": IDS}, ["movie_ids"]))
    return tools


def run_tool(name, args, catalog, config, user_id):
    try:
        if name == "search_movies":
            search = catalog.search_movies if config.semantic_search else catalog.keyword_search
            k = max(20, min(int(args.get("k") or 20), 30))
            seen = catalog.watched.get(user_id, set()) if config.personalization else set()
            # over-fetch so k unwatched movies remain; done in code, not left to the model
            hits = search(args["query"], k + len(seen))
            return [h for h in hits if h["movie_id"] not in seen][:k]
        if name == "filter_movies":
            return catalog.filter_movies(**args)
        if name == "get_movie_details":
            return catalog.get_movie_details(**args)
        if name == "exclude_watched" and config.personalization:
            # user_id comes from the request, never from the model
            return catalog.exclude_watched(args["movie_ids"], user_id)
        return {"error": f"unknown tool {name}"}
    except (TypeError, KeyError, ValueError) as e:
        return {"error": f"bad arguments: {e}"}


def extract_constraints(client, request):
    resp = client.messages.create(
        model=MODEL, max_tokens=500, tools=[CONSTRAINT_TOOL],
        tool_choice={"type": "tool", "name": "set_constraints"},
        system="Always answer by calling the set_constraints tool.",
        messages=[{"role": "user", "content": request}])
    return next((b.input for b in resp.content if b.type == "tool_use"), {})


def recommend(client, catalog, request, user_id=None, n=3, constraints=None, config=None):
    """constraints: pass hand labels during evaluation; None means extract with the LLM."""
    config = config or Config()
    if constraints is None:
        constraints = extract_constraints(client, request)
    uid = user_id if config.personalization else None

    system = (f"You are a movie recommendation agent. Recommend up to {n} movies. "
              "Use only movies returned by the tools and base explanations on their details. "
              "In search queries describe only story, theme and mood; leave runtime and year to filter_movies. "
              f"Check details for at most {max(5, n)} candidates, then submit. Respect soft preferences such as tone: "
              "if the user wants something lighter, avoid horror and very dark films. "
              "Finish by calling submit_recommendations.")
    messages = [{"role": "user", "content":
                 f"{request}\n\nHard constraints: {json.dumps(constraints)}"}]
    trace, valid, rejected, retried = [], [], [], False

    for step in range(config.max_steps):
        # keep the last two steps for submitting (and one retry) so we never run out silently
        closing = step >= config.max_steps - 2
        tools = [SUBMIT] if closing else build_tools(config)
        prompt = system + (" Stop searching and call submit_recommendations now." if closing else "")
        resp = client.messages.create(model=MODEL, max_tokens=2000, system=prompt,
                                      tools=tools, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": "Call submit_recommendations to finish."})
            continue

        results, done = [], False
        for call in calls:
            trace.append({"tool": call.name, "input": call.input})
            if call.name == "submit_recommendations":
                picks = call.input.get("recommendations", [])[:n]
                if not config.validator:
                    valid, rejected, done = picks, [], True
                    output = "accepted"
                else:
                    valid, rejected = validate(picks, catalog, constraints, user_id)
                    done = not rejected or retried
                    retried = True
                    output = "accepted" if done else {
                        "rejected": rejected, "instruction": "Replace these and resubmit the full list."}
            else:
                output = run_tool(call.name, call.input, catalog, config, uid)
            results.append({"type": "tool_result", "tool_use_id": call.id,
                            "content": json.dumps(output)})
        if done:
            break
        messages.append({"role": "user", "content": results})

    return {"recommendations": valid, "rejected": rejected,
            "constraints": constraints, "trace": trace}
