"""FastAPI service exposing the RAG pipeline.

Run:  uvicorn app.api:app --reload
Docs: http://localhost:8000/docs
"""
import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.ingest import SUPPORTED, ingest_path
from app.rag import answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("api")

app = FastAPI(title="Document Q&A (RAG)", version="1.0.0")
UPLOAD_DIR = Path("uploads")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["How many days of annual leave do I get?"])
    k: int | None = Field(None, ge=1, le=20, description="Number of chunks to retrieve")


class Source(BaseModel):
    source: str
    page: int | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int


@app.get("/health")
def health():
    return {"status": "ok", "provider": config.PROVIDER}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Use {sorted(SUPPORTED)}")
    UPLOAD_DIR.mkdir(exist_ok=True)
    dest = UPLOAD_DIR / Path(file.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        n = ingest_path(dest)
    except Exception as exc:  # surface model/connection problems clearly
        logger.exception("Ingestion failed")
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc
    return {"file": dest.name, "chunks_stored": n}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return answer_question(req.question, k=req.k)
    except Exception as exc:
        logger.exception("Question answering failed")
        raise HTTPException(500, f"Failed to answer: {exc}") from exc
