from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.pipeline import Pipeline


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = Pipeline()
    app.state.rag.ingest("data")  # documents are added through the repo, not by web users
    yield


app = FastAPI(title="Ask My Docs", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "chunks": len(request.app.state.rag.chunks)}


@app.post("/ask")
def ask(body: Question, request: Request):
    try:
        return request.app.state.rag.ask(body.question)
    except OSError as error:
        raise HTTPException(502, "The model provider is unavailable") from error
