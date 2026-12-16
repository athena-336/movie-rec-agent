import os
import threading
from pathlib import Path

from anthropic import Anthropic
from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import recommend
from .catalog import load_catalog
from .limits import DailyLimiter
from .llm_openai import OpenAICompat

app = FastAPI(title="Movie Recommendation Agent")
catalog = load_catalog()
limiter = DailyLimiter()
busy = threading.Semaphore(int(os.getenv("MAX_CONCURRENT", 1)))  # a local model serves one at a time


def make_client():
    # LLM_PROVIDER=openai uses any OpenAI-compatible API (Gemini, Groq, OpenRouter); default is Anthropic format
    return OpenAICompat() if os.getenv("LLM_PROVIDER") == "openai" else Anthropic()


INDEX = Path(__file__).parent / "static" / "index.html"


def poster_url(path):
    # TMDB serves images from a public CDN; w342 is plenty for a 150 px card
    return f"https://image.tmdb.org/t/p/w342{path}" if path else None


class Request(BaseModel):
    request: str = Field(min_length=1, max_length=500)
    user_id: str | None = None
    n: int = Field(3, ge=1, le=10)


def client_key(http):
    # behind a proxy or tunnel the real address is in this header
    forwarded = http.headers.get("cf-connecting-ip") or http.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (http.client.host if http.client else "unknown")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX)


@app.get("/limits")
def get_limits(http: HttpRequest):
    return {"per_user_per_day": limiter.per_ip, "remaining_today": limiter.remaining(client_key(http))}


@app.post("/recommend")
def post_recommend(body: Request, http: HttpRequest):
    key = client_key(http)
    refused = limiter.take(key)
    if refused:
        text = ("Today's site-wide limit has been reached. Please try again tomorrow." if refused == "site"
                else "You have used today's free requests. Please try again tomorrow.")
        raise HTTPException(429, text)
    if not busy.acquire(blocking=False):
        limiter.refund(key)
        raise HTTPException(503, "The model is busy with another request. Please try again in a minute.")
    try:
        # the SDKs read their API key and base URL from the environment
        result = recommend(make_client(), catalog, body.request, body.user_id, body.n)
    except Exception:
        limiter.refund(key)
        raise HTTPException(502, "The recommendation failed. Please try again.")
    finally:
        busy.release()
    for pick in result["recommendations"]:
        movie = catalog.movies.get(pick["movie_id"], {})
        pick.update(year=movie.get("year"), runtime=movie.get("runtime"), genres=movie.get("genres"),
                    poster=poster_url(movie.get("poster_path")))
    result["remaining_today"] = limiter.remaining(key)
    return result
