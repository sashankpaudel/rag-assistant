"""HTTP API. Run: DOCS=./docs uvicorn app:app"""
import os
from urllib.error import URLError

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import Index, answer

app, index = FastAPI(title="RAG assistant"), Index()
index.add_folder(os.environ.get("DOCS", "docs"))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/ask")
def ask(q: Question):
    try:
        return answer(index, q.question)
    except URLError:
        raise HTTPException(503, "Ollama is not running")
