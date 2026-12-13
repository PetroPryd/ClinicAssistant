from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.embeddings import get_model
from app.rag import answer_question


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()  # load the embedding model once at startup, not on the first request
    yield


app = FastAPI(title="Clinic Assistant", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class RetrievedSource(BaseModel):
    source: str
    heading: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    refused: bool
    retrieved: list[RetrievedSource]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result = answer_question(request.question)
    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        refused=result.refused,
        retrieved=[
            RetrievedSource(source=c.source, heading=c.heading, distance=round(c.distance, 4))
            for c in result.retrieved
        ],
    )