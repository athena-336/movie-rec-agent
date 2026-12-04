# Conversational Movie Recommendation Agent

Status: agent, validator, ablation runner, TMDB catalog builder and FAISS search.
Without data/catalog.json the app falls back to a 7-movie toy catalog.

## Build the data

    export TMDB_API_KEY=...
    python scripts/build_catalog.py

Movie metadata comes from TMDB; ratings from GroupLens MovieLens.
user_id is a MovieLens userId such as "1".

## Run

    pip install -r requirements.txt
    python -m pytest            # offline, no API key

    export ANTHROPIC_API_KEY=...   # never commit this
    uvicorn app.main:app --reload

    curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
      -d '{"request": "a mind-bending sci-fi under two hours", "user_id": "1"}'

## Docker

Start the LM Studio server (port 1234) with `qwen/qwen3-8b` loaded, then:

    docker compose up --build

Open http://localhost:8000/docs. The first build downloads dependencies and builds embeddings.

To use the Claude API instead:

    ANTHROPIC_BASE_URL=https://api.anthropic.com ANTHROPIC_API_KEY=your_key \
    AGENT_MODEL=claude-sonnet-5-5 docker compose up --build

## To do
- Collaborative filtering and no-tool LLM baselines
- ReDial test set with hand-labelled constraints
- NDCG@10 / Recall@10 (needs a rank mode) and human ratings
