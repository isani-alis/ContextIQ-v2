from __future__ import annotations

import json
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Dict, List

# Suppress ChromaDB telemetry noise (0.6.x capture() signature bug)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from backend.agent.graph import (
    AgentState,
    build_graph,
    build_retrieval_graph,
    stream_answer,
)
from backend.ingestion.parser import SUPPORTED_EXTENSIONS, ingest_file
from backend.retrieval.vector_store import VectorStore

load_dotenv()

UPLOAD_DIR = Path(__file__).parent.parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_store: VectorStore | None = None
_graph = None
_retrieval_graph = None
_llm: ChatOllama | None = None
_sessions: Dict[str, List[dict]] = {}


# ------------------------------------------------------------------
# Lifespan — initialise store on startup so ChromaDB is loaded once
# ------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store
    _store = VectorStore()
    yield


app = FastAPI(title="ContextIQ API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Singletons
# ------------------------------------------------------------------


def _get_llm() -> ChatOllama:
    global _llm
    if _llm is None:
        _llm = ChatOllama(model="llama3.2", temperature=0)
    return _llm


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def _require_index():
    store = _get_store()
    if not store.chunks:
        raise HTTPException(status_code=400, detail="No documents ingested yet. Upload files first.")
    return store


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(_require_index(), _get_llm())
    return _graph


def _get_retrieval_graph():
    global _retrieval_graph
    if _retrieval_graph is None:
        _retrieval_graph = build_retrieval_graph(_require_index(), _get_llm())
    return _retrieval_graph


def _reset_graphs():
    global _graph, _retrieval_graph
    _graph = None
    _retrieval_graph = None


# ------------------------------------------------------------------
# /ingest  — incremental by default
# ------------------------------------------------------------------


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...), overwrite: bool = False):
    store = _get_store()

    all_chunks = []
    saved_files = []

    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")

        dest = UPLOAD_DIR / file.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_files.append(dest)

        try:
            chunks = ingest_file(dest)
            all_chunks.extend(chunks)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Error parsing {file.filename}: {e}") from e

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in uploaded files.")

    if overwrite or not store.chunks:
        store.build(all_chunks)
    else:
        store.add(all_chunks)

    _reset_graphs()

    return {
        "status": "ok",
        "files": [f.name for f in saved_files],
        "chunks_added": len(all_chunks),
        "total_chunks": len(store.chunks),
    }


# ------------------------------------------------------------------
# /files
# ------------------------------------------------------------------


@app.get("/files")
async def list_files():
    store = _get_store()
    files = store.get_indexed_files()
    return {"files": files, "total_chunks": len(store.chunks)}


@app.delete("/files")
async def clear_files():
    global _store
    _get_store().clear()
    _store = VectorStore()
    _reset_graphs()
    return {"status": "cleared"}


# ------------------------------------------------------------------
# /query  — blocking (kept for RAGAS eval)
# ------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"


@app.post("/query")
async def query(req: QueryRequest):
    graph = _get_graph()
    history = _sessions.get(req.session_id, [])

    initial_state: AgentState = {
        "query": req.question,
        "condensed_query": req.question,
        "expanded_queries": [req.question],
        "history": history,
        "candidates": [],
        "reranked": [],
        "confident": False,
        "answer": "",
        "citations": [],
        "context": "",
    }

    result = graph.invoke(initial_state)

    _sessions[req.session_id] = (history + [
        {"role": "user", "content": req.question},
        {"role": "assistant", "content": result["answer"]},
    ])[-20:]

    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "confident": result["confident"],
        "condensed_query": result["condensed_query"],
        "session_id": req.session_id,
    }


# ------------------------------------------------------------------
# /query/stream  — SSE streaming
# Protocol:
#   event: citations  → {citations, confident, condensed_query}
#   event: token      → {token}
#   event: done       → {}
#   event: error      → {message}
# ------------------------------------------------------------------


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    retrieval_graph = _get_retrieval_graph()
    llm = _get_llm()
    history = _sessions.get(req.session_id, [])

    initial_state: AgentState = {
        "query": req.question,
        "condensed_query": req.question,
        "expanded_queries": [req.question],
        "history": history,
        "candidates": [],
        "reranked": [],
        "confident": False,
        "answer": "",
        "citations": [],
        "context": "",
    }

    async def event_generator() -> AsyncIterator[str]:
        try:
            state = retrieval_graph.invoke(initial_state)
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"
            return

        yield (
            f"event: citations\n"
            f"data: {json.dumps({'citations': state['citations'], 'confident': state['confident'], 'condensed_query': state['condensed_query']})}\n\n"
        )

        full_answer = ""
        try:
            async for token in stream_answer(state, llm):
                full_answer += token
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"
            return

        yield "event: done\ndata: {}\n\n"

        _sessions[req.session_id] = (history + [
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": full_answer},
        ])[-20:]

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ------------------------------------------------------------------
# /session
# ------------------------------------------------------------------


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    _sessions.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}


@app.get("/session/{session_id}/history")
async def get_history(session_id: str):
    return {"history": _sessions.get(session_id, []), "session_id": session_id}


# ------------------------------------------------------------------
# /health
# ------------------------------------------------------------------


@app.get("/health")
async def health():
    store = _get_store()
    return {
        "status": "ok",
        "index_ready": len(store.chunks) > 0,
        "chunks": len(store.chunks),
        "files": store.get_indexed_files(),
    }
