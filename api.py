"""
api.py  -  AgentScholar REST API
─────────────────────────────────────────────────────────────────────────────
FastAPI-based REST API for AgentScholar.
Allows programmatic access to the research pipeline.

Endpoints:
  POST /api/ask          - Ask a research question
  POST /api/upload       - Upload and index a document
  GET  /api/status       - Get system status and daily usage
  GET  /api/history      - Get question history
  POST /api/rebuild      - Rebuild the vector index
  GET  /docs             - Auto-generated Swagger UI

Usage:
  python api.py
  # or
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

load_dotenv()

from vector_store import VectorStoreManager
from tools import set_vector_store
from tasks import (
    ResearchCrew,
    check_daily_limit,
    get_daily_usage,
    get_remaining_questions,
    DAILY_LIMIT,
)
from export import generate_pdf_report

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AgentScholar API",
    description=(
        "Multi-Agent AI Research Assistant API. "
        "Upload documents, ask research questions, get verified answers."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins for open-source usage (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared singletons ─────────────────────────────────────────────────────────
_vsm: Optional[VectorStoreManager] = None
_crew: Optional[ResearchCrew] = None
_history: list = []


def get_vsm() -> VectorStoreManager:
    global _vsm
    if _vsm is None:
        logger.info("Initialising VectorStoreManager ...")
        _vsm = VectorStoreManager()
        _vsm.build_or_load()
        set_vector_store(_vsm)
    return _vsm


def get_crew() -> ResearchCrew:
    global _crew
    if _crew is None:
        logger.info("Initialising ResearchCrew ...")
        _crew = ResearchCrew()
    return _crew


# ── Request / Response models ─────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        example="What are the main findings in the uploaded research paper?",
    )
    export_pdf: bool = Field(
        default=False,
        description="If true, also generate a PDF report of the answer.",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    provider: str
    confidence: str
    questions_remaining: int
    timestamp: str
    pdf_url: Optional[str] = None


class StatusResponse(BaseModel):
    status: str
    total_vectors: int
    embedding_model: str
    daily_limit: int
    questions_used: int
    questions_remaining: int
    groq_configured: bool
    gemini_configured: bool
    version: str


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    total_vectors: int
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Pre-load the vector store on startup."""
    logger.info("AgentScholar API starting up ...")
    get_vsm()
    logger.info("API ready.")


@app.get("/", tags=["General"])
async def root():
    """API root — confirms the service is running."""
    return {
        "name": "AgentScholar API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": ["/api/ask", "/api/upload", "/api/status", "/api/history"],
    }


@app.get("/api/status", response_model=StatusResponse, tags=["System"])
async def get_status():
    """Get current system status, index stats, and daily usage."""
    vsm = get_vsm()
    stats = vsm.get_index_stats()
    usage = get_daily_usage()

    return StatusResponse(
        status=stats.get("status", "unknown"),
        total_vectors=stats.get("total_vectors", 0),
        embedding_model=stats.get("embedding_model", "unknown"),
        daily_limit=DAILY_LIMIT,
        questions_used=usage.get("count", 0),
        questions_remaining=get_remaining_questions(),
        groq_configured=bool(os.getenv("GROQ_API_KEY", "")),
        gemini_configured=bool(os.getenv("GEMINI_API_KEY", "")),
        version="1.0.0",
    )


@app.post("/api/ask", response_model=AskResponse, tags=["Research"])
async def ask_question(request: AskRequest):
    """
    Ask a research question.

    The question is processed through the full 3-agent pipeline:
    Researcher → Analyzer → Fact Checker.

    Returns a detailed, verified answer with source citations.
    """
    if not check_daily_limit():
        usage = get_daily_usage()
        raise HTTPException(
            status_code=429,
            detail=f"Daily limit reached ({usage['count']}/{DAILY_LIMIT}). Resets tomorrow.",
        )

    vsm = get_vsm()
    stats = vsm.get_index_stats()
    if stats.get("total_vectors", 0) == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload documents first via POST /api/upload",
        )

    logger.info(f"API question: '{request.question[:80]}...'")

    try:
        crew = get_crew()
        answer = crew.run(request.question)
    except Exception as exc:
        logger.error(f"Crew failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    # Detect provider from answer
    provider = "Gemini" if "gemini" in answer.lower() else "Groq"

    # Extract confidence if present
    confidence = "N/A"
    if "confidence:" in answer.lower():
        for line in answer.split("\n"):
            if "confidence:" in line.lower():
                confidence = line.split(":")[-1].strip()
                break

    # Save to history
    entry = {
        "question": request.question,
        "answer": answer,
        "provider": provider,
        "timestamp": datetime.now().isoformat(),
    }
    _history.append(entry)

    # Optionally generate PDF
    pdf_url = None
    if request.export_pdf:
        try:
            pdf_path = generate_pdf_report(request.question, answer)
            pdf_url = f"/api/download/{Path(pdf_path).name}"
        except Exception as exc:
            logger.warning(f"PDF generation failed: {exc}")

    return AskResponse(
        question=request.question,
        answer=answer,
        provider=provider,
        confidence=confidence,
        questions_remaining=get_remaining_questions(),
        timestamp=datetime.now().isoformat(),
        pdf_url=pdf_url,
    )


@app.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and index a document (PDF, TXT, or DOCX).

    The file is chunked, embedded, and added to the FAISS vector store.
    """
    allowed = {".pdf", ".txt", ".docx"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Allowed: {allowed}",
        )

    vsm = get_vsm()

    try:
        content = await file.read()

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        # Index the file
        chunks = vsm.ingest_file(tmp_path)
        os.unlink(tmp_path)

        # Persist to documents directory
        dest = Path(os.getenv("DOCUMENTS_DIR", "./documents")) / file.filename
        dest.write_bytes(content)

        stats = vsm.get_index_stats()

        # Reset crew to pick up new content
        global _crew
        _crew = None

        logger.info(f"Indexed '{file.filename}' → {chunks} chunks")

        return UploadResponse(
            filename=file.filename,
            chunks_indexed=chunks,
            total_vectors=stats.get("total_vectors", 0),
            message=f"Successfully indexed {file.filename} into {chunks} chunks.",
        )

    except Exception as exc:
        logger.error(f"Upload failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/history", tags=["Research"])
async def get_history(limit: int = 20):
    """Get the last N research questions and answers."""
    return {
        "total": len(_history),
        "history": _history[-limit:],
    }


@app.post("/api/rebuild", tags=["System"])
async def rebuild_index():
    """Rebuild the vector index from the documents directory."""
    vsm = get_vsm()
    try:
        vsm.build_or_load(force_rebuild=True)
        global _crew
        _crew = None
        stats = vsm.get_index_stats()
        return {
            "message": "Index rebuilt successfully.",
            "total_vectors": stats.get("total_vectors", 0),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/download/{filename}", tags=["Export"])
async def download_file(filename: str):
    """Download a generated PDF report."""
    file_path = Path(f"./exports/{filename}")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        filename=filename,
    )


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )