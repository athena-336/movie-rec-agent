from anthropic import Anthropic
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import recommend
from .catalog import load_catalog

app = FastAPI(title="Movie Recommendation Agent")
catalog = load_catalog()


class Request(BaseModel):
    request: str = Field(min_length=1)
    user_id: str | None = None
    n: int = Field(3, ge=1, le=10)


@app.post("/recommend")
def post_recommend(body: Request):
    # Anthropic() reads ANTHROPIC_API_KEY from the environment
    return recommend(Anthropic(), catalog, body.request, body.user_id, body.n)
