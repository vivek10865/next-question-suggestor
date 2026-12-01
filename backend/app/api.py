"""Web layer: POST /api/ask and the chat page at /. Run: uvicorn api:app --reload"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import generator as g
from common import BASE_DIR
from retriever import load_resources

state = {}


@asynccontextmanager
async def lifespan(app):
    state["groq"] = g.groq_client()
    state["resources"] = load_resources()
    yield


app = FastAPI(title="Document Q&A", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


@app.post("/api/ask")
def ask(body: AskRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty")
    try:
        print(f"\nQuestion: {question}")
        result = g.generate_answer(question, state["groq"], state["resources"])
        g.display_result(result)  # same terminal report as `python generator.py`
        return result
    except Exception as error:
        raise HTTPException(502, f"{type(error).__name__}: {error}")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "frontend" / "index.html")
