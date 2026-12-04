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

    docker build -t movie-agent .
    docker run -p 8000:8000 -e ANTHROPIC_API_KEY -v "$PWD/data:/srv/data" movie-agent

## To do
- Collaborative filtering and no-tool LLM baselines
- ReDial test set with hand-labelled constraints
- NDCG@10 / Recall@10 (needs a rank mode) and human ratings
