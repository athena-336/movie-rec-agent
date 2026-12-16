# Conversational Movie Recommendation Agent

APANPS5560 group project. A tool-calling agent that recommends movies from a real catalog
(MovieLens + TMDB), respects explicit constraints and skips watched titles.

## Demo

![The Late Show web page](docs/demo.png)

Ask in plain language. The agent finds candidates with semantic search, applies the constraints it understood (shown as the Filter tags), skips titles the user has already rated, and explains each pick.

## Run it yourself (Docker)

1. In LM Studio, load `qwen/qwen3-8b` (context length 8192 or more) and start the server on port 1234.
2. Then:

        docker build -t movie-agent .
        docker run --rm -p 8000:8000 movie-agent

3. Open http://localhost:8000 for the web page, or http://localhost:8000/docs for the API.

Limits (in memory, reset on restart): `DAILY_LIMIT_PER_IP` (default 5), `DAILY_LIMIT_TOTAL` (default 100), `MAX_CONCURRENT` (default 1). Add `-e` for each to `docker run` to change them.

Posters: `data/catalog.json` needs a `poster_path` per movie. If your copy lacks it, run `python scripts/add_posters.py` once (reads `data/tmdb_cache`, no key or network needed), then rebuild the image. Without posters the page shows a "No poster" box. Poster images come from TMDB, which requires the attribution line in the page footer.

Other OpenAI-compatible APIs (Gemini, Groq, OpenRouter): set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `AGENT_MODEL`, for example

    export OPENAI_API_KEY=<your key>
    docker run --rm -p 8000:8000 -e LLM_PROVIDER=openai -e OPENAI_API_KEY \
      -e OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/ \
      -e AGENT_MODEL=gemini-3.5-flash-lite -e MAX_CONCURRENT=3 movie-agent

`gemini-3.5-flash-lite` on the Gemini free tier worked in manual testing (`gemini-3.8-flash` was not confirmed). The adapter is `app/llm_openai.py`; it is only used when `LLM_PROVIDER=openai`, so the evaluation code is unchanged. Free-tier limits and model names change, so check the provider's current docs.

The first request builds the embeddings and takes longer.
To use the Claude API instead:
`docker run --rm -p 8000:8000 -e ANTHROPIC_BASE_URL=https://api.anthropic.com -e ANTHROPIC_API_KEY -e AGENT_MODEL=claude-sonnet-5-5 movie-agent`

## Run without Docker

    pip install -r requirements.txt
    export ANTHROPIC_BASE_URL=http://localhost:1234
    export ANTHROPIC_API_KEY=lmstudio
    export AGENT_MODEL=qwen/qwen3-8b
    uvicorn app.main:app

`user_id` is a MovieLens userId such as "1".

## Evaluation

    python -m pytest                                   # offline
    python -m eval.run ranking --systems cf            # no LLM needed
    python -m eval.run ranking --limit 5               # cf, no-tool LLM, agent rank mode
    python -m eval.run requests --limit 5 --allow-unverified    # trial run with ablations
    python -m eval.rating_sheet results/requests_qwen-qwen3-8b.jsonl

Runs resume from `results/`. Delete that file after changing prompts or code.

### Before reporting numbers
- `eval/requests.jsonl` constraints were drafted by keyword rules, then reviewed by an AI
  assistant (Claude), not by human annotators. Report this.
- Labelling rule: only explicitly requested genres and decades; several genres means all
  must match. Open "A or B" tastes keep one genre or none, and rating (R) or
  black-and-white requests are not encoded.
- User profiles for ReDial requests are simulated (ReDial users are not MovieLens users).
- Agent rank mode is a single LLM call with catalog details, not the tool loop.
- The agent receives labelled constraints, so constraint extraction is not evaluated.
- The validator enforces the same rules that valid_share measures; report this.
- Watched titles are removed in code during search, not by the model's own choice.

## Results

Model: `qwen/qwen3-8b` (MLX, 4-bit) in LM Studio, context length 8192.

Ranking (50 users; 5 held-out liked movies among 99 unseen):

| System | NDCG@10 | Recall@10 |
|---|---|---|
| Collaborative filtering | 0.618 | 0.664 |
| LLM, titles only | 0.131 | 0.168 |
| LLM with catalog details (agent rank mode) | 0.080 | 0.108 |
| Random order (simulated) | 0.074 | 0.097 |

Request handling (first 30 test requests, 3 recommendations each):

| System | valid_share | fill_rate | Valid out of 90 |
|---|---|---|---|
| Collaborative filtering | 0.156 | 1.000 | 14 |
| LLM, no tools | 0.711 | 1.000 | 64 |
| Agent | 1.000 | 0.900 | 81 |
| Agent without semantic search | 1.000 | 0.689 | 62 |
| Agent without personalization | 1.000 | 0.944 | 85 |
| Agent without validator | 1.000 | 0.867 | 78 |

Read these with the limitations above.

## Data
- Movie metadata from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.
- Ratings: MovieLens ml-latest-small (GroupLens), see `data/ml-latest-small/README.txt`.
- Test requests: ReDial (Li et al., 2018), CC BY 4.0.

To rebuild the catalog: `export TMDB_API_KEY=...` then `python scripts/build_catalog.py`.
To redraft requests: `python -m eval.redial path/to/redial_folder`.
