"""FastAPI service for local multimodal PDF RAG."""

from __future__ import annotations

import os
import sys
import urllib.request
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.embedding_service.embedder import GeminiEmbedder
from src.embedding_service.qdrant_manager import QdrantManager
from src.generation_service.gemini_rag_llm import GeminiRAG
from src.generation_service.validation import (
    PageReference,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "multimodal_documents")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
GENERATION_MODEL = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite")
DATA_DIR = PROJECT_ROOT / "data"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))

app = FastAPI(
    title="Multimodal RAG API",
    description="Question answering over PDF pages using Gemini multimodal embeddings, Qdrant, and a vision-capable Gemini model.",
    version="1.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

qdrant_manager: QdrantManager | None = None
embedder: GeminiEmbedder | None = None
rag_llm: GeminiRAG | None = None
startup_error: str | None = None


def init_qdrant_manager() -> QdrantManager:
    try:
        with urllib.request.urlopen(f"{QDRANT_URL.rstrip('/')}/healthz", timeout=2.0) as response:
            if response.status != 200:
                raise RuntimeError(f"Qdrant health check returned HTTP {response.status}")
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach Qdrant at {QDRANT_URL}. Start it with 'docker compose up -d qdrant'."
        ) from exc
    return QdrantManager(url=QDRANT_URL, collection_name=COLLECTION_NAME)


@app.on_event("startup")
def startup_event() -> None:
    global qdrant_manager, embedder, rag_llm, startup_error
    try:
        qdrant_manager = init_qdrant_manager()
        embedder = GeminiEmbedder(model_name=EMBEDDING_MODEL)
        rag_llm = GeminiRAG(model_name=GENERATION_MODEL)
        startup_error = None
        print(f"API ready. Qdrant collection: {COLLECTION_NAME}")
        print(f"Embedding model: {EMBEDDING_MODEL}; generation model: {GENERATION_MODEL}")
    except Exception as exc:
        startup_error = str(exc)
        print(f"API startup initialization failed: {startup_error}")


@app.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
def query_rag(request: QueryRequest) -> QueryResponse:
    if qdrant_manager is None or embedder is None or rag_llm is None:
        raise HTTPException(status_code=503, detail=f"API clients are not ready: {startup_error or 'unknown error'}")

    try:
        query_embedding = embedder.embed_text(request.question)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query embedding failed: {exc}") from exc

    try:
        pages = qdrant_manager.search(query_embedding, limit=request.limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Qdrant retrieval failed: {exc}") from exc

    if not pages:
        return QueryResponse(
            question=request.question,
            answer="No matching document context was found. Add and ingest a PDF first.",
            pages_retrieved=0,
            images=[],
            references=[],
        )

    try:
        answer = rag_llm.answer_question(request.question, pages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {exc}") from exc

    references = [
        PageReference(
            source_filename=str(page.get("source_filename", "Unknown document")),
            page_number=page.get("page_number"),
            score=page.get("score"),
        )
        for page in pages
    ]
    return QueryResponse(
        question=request.question,
        answer=answer,
        pages_retrieved=len(pages),
        images=[page["image_base64"] for page in pages],
        references=references,
    )


@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Save a PDF into data/; the watcher will ingest it on its next scan."""
    original_name = (file.filename or "document.pdf").replace("\\", "/")
    filename = os.path.basename(original_name)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / filename
    temporary = DATA_DIR / f".{uuid.uuid4().hex}.upload"
    total_bytes = 0
    first_bytes = b""
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024

    try:
        with temporary.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                if not first_bytes:
                    first_bytes = chunk[:5]
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail=f"PDF exceeds the {MAX_UPLOAD_MB} MB upload limit.")
                output.write(chunk)
        if first_bytes != b"%PDF-":
            raise HTTPException(status_code=400, detail="The uploaded file does not have a valid PDF header.")
        # Atomic replacement avoids the watcher reading a half-uploaded file.
        temporary.replace(destination)
    except HTTPException:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not save uploaded PDF: {exc}") from exc
    finally:
        await file.close()

    return UploadResponse(
        status="saved",
        filename=filename,
        message=f"Saved to data/{filename}. The PDF watcher will detect it on its next scan (within about 5 seconds).",
    )


@app.get("/health")
def health_check() -> dict:
    clients_ready = qdrant_manager is not None and embedder is not None and rag_llm is not None
    count = None
    if qdrant_manager is not None:
        try:
            count = qdrant_manager.collection_count()
        except Exception:
            pass
    return {
        "status": "healthy" if clients_ready else "degraded",
        "collection": COLLECTION_NAME,
        "points": count,
        "details": {
            "qdrant_connected": qdrant_manager is not None,
            "embedder_initialized": embedder is not None,
            "llm_initialized": rag_llm is not None,
            "startup_error": startup_error,
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)
