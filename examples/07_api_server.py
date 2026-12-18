from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from topqir import Topqir

state: dict[str, Topqir] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = Topqir(backend="openvino")
    yield
    state.clear()


app = FastAPI(title="Topqir embeddings", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


class EmbedResponse(BaseModel):
    dimensions: int
    embeddings: list[list[float]]


@app.post("/embed")
def embed(request: EmbedRequest) -> EmbedResponse:
    model = state["model"]
    return EmbedResponse(dimensions=model.dimensions, embeddings=model.encode(request.texts).tolist())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
