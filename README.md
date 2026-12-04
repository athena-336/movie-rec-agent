# Conversational Movie Recommendation Agent

APANPS5560 group project. A tool-calling agent that recommends movies from a real catalog
(MovieLens + TMDB), respects explicit constraints and skips watched titles.

## Run with Docker

1. In LM Studio, load `qwen/qwen3-8b` (context length 8192 or more) and start the server on port 1234.
2. Then:

        docker build -t movie-agent .
        docker run --rm -p 8000:8000 movie-agent

3. Open http://localhost:8000/docs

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
- `eval/requests.jsonl` is a **draft**: constraints were guessed by keyword rules.
  Check every line and set `"verified": true`.
- User profiles for ReDial requests are simulated (ReDial users are not MovieLens users).
- Agent rank mode is a single LLM call with catalog details, not the tool loop.
- The agent receives labelled constraints, so constraint extraction is not evaluated.
- The validator enforces the same rules that valid_share measures; report this.
- Watched titles are removed in code during search, not by the model's own choice.

## Data
- Movie metadata from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.
- Ratings: MovieLens ml-latest-small (GroupLens), see `data/ml-latest-small/README.txt`.
- Test requests: ReDial (Li et al., 2018), CC BY 4.0.

To rebuild the catalog: `export TMDB_API_KEY=...` then `python scripts/build_catalog.py`.
To redraft requests: `python -m eval.redial path/to/redial_folder`.
