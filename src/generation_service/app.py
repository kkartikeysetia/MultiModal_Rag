"""FastAPI service for local multimodal PDF RAG and document management."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Any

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
    DeleteDocumentResponse, DocumentInfo, DocumentsResponse, PageReference,
    QueryRequest, QueryResponse, UploadResponse,
)

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "multimodal_documents")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
GENERATION_MODEL = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite")
DATA_DIR = PROJECT_ROOT / "data"
STATE_FILE = DATA_DIR / ".processed_files.json"
INGESTION_STATUS_FILE = DATA_DIR / ".ingestion_status.json"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))

app = FastAPI(
    title="Multimodal RAG API",
    description="Multimodal PDF question answering, ingestion status, and local document management.",
    version="1.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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
        raise RuntimeError(f"Cannot reach Qdrant at {QDRANT_URL}. Start Qdrant first.") from exc
    return QdrantManager(url=QDRANT_URL, collection_name=COLLECTION_NAME)


def calculate_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_json_file(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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
        return QueryResponse(question=request.question,
            answer="No matching document context was found. Add and ingest a PDF first.",
            pages_retrieved=0, images=[], references=[])
    try:
        answer = rag_llm.answer_question(request.question, pages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {exc}") from exc
    references = [PageReference(
        source_filename=str(page.get("source_filename", "Unknown document")),
        page_number=page.get("page_number"), score=page.get("score"),
    ) for page in pages]
    return QueryResponse(question=request.question, answer=answer,
        pages_retrieved=len(pages), images=[page["image_base64"] for page in pages],
        references=references)


@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Save a local PDF; identical content is a no-op and changed content is re-indexed."""
    original_name = (file.filename or "document.pdf").replace("\\", "/")
    filename = Path(original_name).name
    if not filename or filename in {".", ".."} or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files with a valid filename are supported.")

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

        if destination.exists():
            if calculate_file_hash(temporary) == calculate_file_hash(destination):
                temporary.unlink(missing_ok=True)
                return UploadResponse(status="already_exists", filename=filename,
                    message=f"{filename} already exists with identical content. No replacement or re-ingestion is needed.")

        try:
            temporary.replace(destination)
        except PermissionError as exc:
            raise HTTPException(status_code=409,
                detail=f"Windows could not replace {filename}. Close PDF viewers or Explorer preview and retry.") from exc
    except HTTPException:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not save uploaded PDF: {exc}") from exc
    finally:
        await file.close()

    return UploadResponse(status="saved", filename=filename,
        message=f"Saved data/{filename}. The watcher will detect it on its next scan (about 5 seconds).")


@app.get("/documents", response_model=DocumentsResponse)
def list_documents() -> DocumentsResponse:
    """List local PDFs and combine filesystem, watcher, and Qdrant indexing state."""
    if qdrant_manager is None:
        raise HTTPException(status_code=503, detail="Qdrant is not ready.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed_state = read_json_file(STATE_FILE)
    ingestion_state = read_json_file(INGESTION_STATUS_FILE)
    try:
        indexed_summaries = qdrant_manager.list_documents()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read document metadata from Qdrant: {exc}") from exc

    best_by_filename: dict[str, dict[str, Any]] = {}
    for item in indexed_summaries:
        filename = item["filename"]
        current = best_by_filename.get(filename)
        if current is None or item["indexed_pages"] > current["indexed_pages"]:
            best_by_filename[filename] = item

    documents: list[DocumentInfo] = []
    for pdf_path in sorted(DATA_DIR.glob("*.pdf"), key=lambda p: p.name.lower()):
        try:
            stat = pdf_path.stat()
            current_hash = calculate_file_hash(pdf_path)
        except OSError:
            continue
        processed = processed_state.get(pdf_path.name, {})
        ingest = ingestion_state.get(pdf_path.name, {})
        qdrant_doc = best_by_filename.get(pdf_path.name, {})
        indexed_pages = int(qdrant_doc.get("indexed_pages") or 0)
        total_pages = qdrant_doc.get("total_pages") or processed.get("pages") or ingest.get("total_pages")
        same_version_processed = processed.get("sha256") == current_hash
        if ingest.get("file_sha256") == current_hash and ingest.get("status") in {"processing", "failed"}:
            # Report progress for the version currently being processed, not an older complete version.
            indexed_pages = int(ingest.get("pages_completed") or 0)

        if same_version_processed and total_pages and indexed_pages >= int(total_pages):
            document_status = "indexed"
        elif ingest.get("file_sha256") == current_hash and ingest.get("status") == "failed":
            document_status = "failed"
        elif ingest.get("file_sha256") == current_hash and ingest.get("status") == "processing":
            document_status = "processing"
        elif indexed_pages > 0:
            document_status = "processing"
        else:
            document_status = "pending"

        documents.append(DocumentInfo(
            filename=pdf_path.name,
            size_bytes=stat.st_size,
            total_pages=int(total_pages) if total_pages is not None else None,
            indexed_pages=indexed_pages,
            status=document_status,
            file_sha256=current_hash,
            updated_at=ingest.get("updated_at") or processed.get("processed_at"),
            error=ingest.get("error") if document_status == "failed" else None,
        ))

    return DocumentsResponse(
        total_documents=len(documents),
        total_indexed_pages=sum(item.indexed_pages for item in documents if item.status == "indexed"),
        documents=documents,
    )


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str) -> DeleteDocumentResponse:
    """Safely remove one PDF and all Qdrant versions indexed under its filename."""
    if qdrant_manager is None:
        raise HTTPException(status_code=503, detail="Qdrant is not ready.")
    normalized = filename.replace("\\", "/")
    if Path(normalized).name != normalized or not normalized.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Provide a single PDF filename, not a path.")
    pdf_path = DATA_DIR / normalized
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail=f"{normalized} was not found in the local data folder.")

    ingest = read_json_file(INGESTION_STATUS_FILE).get(normalized, {})
    if ingest.get("status") == "processing":
        raise HTTPException(status_code=409, detail="This PDF is currently being indexed. Wait until ingestion finishes, then delete it.")

    # Rename first: if Windows has locked the PDF, fail before deleting any Qdrant points.
    tombstone = DATA_DIR / f".{uuid.uuid4().hex}.deleting"
    try:
        pdf_path.replace(tombstone)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail="Windows cannot move this PDF because another program may have it open. Close it and retry.") from exc

    try:
        deleted_points = qdrant_manager.delete_document_by_filename(normalized)
    except Exception as exc:
        try:
            tombstone.replace(pdf_path)
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=f"Qdrant deletion failed; the source PDF was restored when possible: {exc}") from exc

    try:
        tombstone.unlink(missing_ok=True)
        processed_state = read_json_file(STATE_FILE)
        processed_state.pop(normalized, None)
        write_json_file(STATE_FILE, processed_state)
        ingestion_state = read_json_file(INGESTION_STATUS_FILE)
        ingestion_state.pop(normalized, None)
        write_json_file(INGESTION_STATUS_FILE, ingestion_state)
    except Exception as exc:
        raise HTTPException(status_code=500,
            detail=f"Qdrant points were deleted ({deleted_points}), but local cleanup needs attention: {exc}") from exc

    return DeleteDocumentResponse(
        status="deleted", filename=normalized, deleted_points=deleted_points,
        message=f"Deleted {normalized} and removed {deleted_points} indexed page(s) from '{COLLECTION_NAME}'.",
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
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
