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
from starlette.concurrency import run_in_threadpool
from watcher import ingest_pdf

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
INGEST_ON_UPLOAD = os.getenv("INGEST_ON_UPLOAD", "false").lower() in {
    "true", "1", "yes"
}

app = FastAPI(
    title="Multimodal RAG API",
    description="Multimodal PDF question answering, ingestion status, and local document management.",
    version="1.2.0",
)
allowed_origins = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
]

frontend_origin = os.getenv("FRONTEND_ORIGIN", "").strip().rstrip("/")
if frontend_origin:
    allowed_origins.append(frontend_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

qdrant_manager: QdrantManager | None = None
embedder: GeminiEmbedder | None = None
rag_llm: GeminiRAG | None = None
startup_error: str | None = None


def init_qdrant_manager() -> QdrantManager:
    manager = QdrantManager(
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )

    try:
        manager.client.get_collections()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to Qdrant at {QDRANT_URL}. "
            "Check QDRANT_URL and QDRANT_API_KEY."
        ) from exc

    return manager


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

@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_200_OK)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Upload and optionally index a PDF directly into Qdrant."""

    if INGEST_ON_UPLOAD and (qdrant_manager is None or embedder is None):
        raise HTTPException(
            status_code=503,
            detail=f"API clients are not ready: {startup_error or 'unknown error'}",
        )

    original_name = (file.filename or "document.pdf").replace("\\", "/")
    filename = Path(original_name).name

    if not filename or filename in {".", ".."} or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files with a valid filename are supported.",
        )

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
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF exceeds the {MAX_UPLOAD_MB} MB upload limit.",
                    )

                output.write(chunk)

        if first_bytes != b"%PDF-":
            raise HTTPException(
                status_code=400,
                detail="The uploaded file does not have a valid PDF header.",
            )

        uploaded_hash = calculate_file_hash(temporary)

        if INGEST_ON_UPLOAD:
            # Check Qdrant, not the temporary filesystem, for an existing version.
            for document in qdrant_manager.list_documents():
                total_pages = int(document.get("total_pages") or 0)
                indexed_pages = int(document.get("indexed_pages") or 0)

                if (
                    document["filename"] == filename
                    and document.get("file_sha256") == uploaded_hash
                    and total_pages > 0
                    and indexed_pages >= total_pages
                ):
                    temporary.unlink(missing_ok=True)
                    return UploadResponse(
                        status="already_exists",
                        filename=filename,
                        message=f"{filename} is already indexed in Qdrant.",
                    )

        elif destination.exists():
            if calculate_file_hash(destination) == uploaded_hash:
                temporary.unlink(missing_ok=True)
                return UploadResponse(
                    status="already_exists",
                    filename=filename,
                    message=f"{filename} already exists with identical content.",
                )

        temporary.replace(destination)

        if INGEST_ON_UPLOAD:
            try:
                result = await run_in_threadpool(
                    ingest_pdf,
                    destination,
                    qdrant_manager,
                    embedder,
                )

                return UploadResponse(
                    status="indexed",
                    filename=filename,
                    message=(
                        f"{filename} uploaded and indexed successfully. "
                        f"{result['pages']} page(s) stored in Qdrant."
                    ),
                )

            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"PDF uploaded, but indexing failed: {exc}",
                ) from exc

        return UploadResponse(
            status="saved",
            filename=filename,
            message=(
                f"Saved data/{filename}. "
                "The local watcher will detect it on its next scan."
            ),
        )

    except HTTPException:
        temporary.unlink(missing_ok=True)
        raise

    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Could not upload PDF: {exc}",
        ) from exc

    finally:
        await file.close()


@app.get("/documents", response_model=DocumentsResponse)
def list_documents() -> DocumentsResponse:
    """List documents using Qdrant as the persistent source of truth."""

    if qdrant_manager is None:
        raise HTTPException(status_code=503, detail="Qdrant is not ready.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    processed_state = read_json_file(STATE_FILE)
    ingestion_state = read_json_file(INGESTION_STATUS_FILE)

    try:
        indexed_summaries = qdrant_manager.list_documents()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not read document metadata from Qdrant: {exc}",
        ) from exc

    summaries_by_filename: dict[str, list[dict[str, Any]]] = {}

    for item in indexed_summaries:
        summaries_by_filename.setdefault(item["filename"], []).append(item)

    local_files = {
        pdf.name: pdf
        for pdf in DATA_DIR.glob("*.pdf")
    }

    filenames = sorted(
        set(local_files) | set(summaries_by_filename),
        key=str.lower,
    )

    documents: list[DocumentInfo] = []

    for filename in filenames:
        pdf_path = local_files.get(filename)

        if pdf_path is not None:
            try:
                size_bytes = pdf_path.stat().st_size
                current_hash = calculate_file_hash(pdf_path)
            except OSError:
                continue
        else:
            # The original PDF is no longer on the temporary hosting filesystem.
            size_bytes = 0
            current_hash = ""

        candidates = summaries_by_filename.get(filename, [])

        matching = [
            item for item in candidates
            if current_hash and item.get("file_sha256") == current_hash
        ]

        qdrant_doc = max(
            matching or candidates,
            key=lambda item: item["indexed_pages"],
            default={},
        )

        if not current_hash:
            current_hash = str(qdrant_doc.get("file_sha256") or "")

        processed = processed_state.get(filename, {})
        ingest = ingestion_state.get(filename, {})

        indexed_pages = int(qdrant_doc.get("indexed_pages") or 0)
        total_pages = (
            qdrant_doc.get("total_pages")
            or processed.get("pages")
            or ingest.get("total_pages")
        )

        same_ingestion = ingest.get("file_sha256") == current_hash

        if same_ingestion and ingest.get("status") in {"processing", "failed"}:
            indexed_pages = int(ingest.get("pages_completed") or 0)
            total_pages = ingest.get("total_pages") or total_pages

        matching_index = (
            bool(qdrant_doc)
            and qdrant_doc.get("file_sha256") == current_hash
        )

        if same_ingestion and ingest.get("status") == "failed":
            document_status = "failed"
        elif same_ingestion and ingest.get("status") == "processing":
            document_status = "processing"
        elif (
            matching_index
            and total_pages
            and indexed_pages >= int(total_pages)
        ):
            document_status = "indexed"
        elif indexed_pages > 0:
            document_status = "processing"
        else:
            document_status = "pending"

        documents.append(
            DocumentInfo(
                filename=filename,
                size_bytes=size_bytes,
                total_pages=int(total_pages) if total_pages is not None else None,
                indexed_pages=indexed_pages,
                status=document_status,
                file_sha256=current_hash or None,
                updated_at=ingest.get("updated_at") or processed.get("processed_at"),
                error=ingest.get("error") if document_status == "failed" else None,
            )
        )

    return DocumentsResponse(
        total_documents=len(documents),
        total_indexed_pages=sum(
            item.indexed_pages
            for item in documents
            if item.status == "indexed"
        ),
        documents=documents,
    )


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str) -> DeleteDocumentResponse:
    """Delete a document from Qdrant, whether or not its PDF remains locally."""

    if qdrant_manager is None:
        raise HTTPException(status_code=503, detail="Qdrant is not ready.")

    normalized = filename.replace("\\", "/")

    if Path(normalized).name != normalized or not normalized.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Provide a single PDF filename, not a path.",
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = DATA_DIR / normalized
    ingest = read_json_file(INGESTION_STATUS_FILE).get(normalized, {})

    if ingest.get("status") == "processing":
        raise HTTPException(
            status_code=409,
            detail="This PDF is currently being indexed. Wait until ingestion finishes, then delete it.",
        )

    tombstone = None

    if pdf_path.is_file():
        tombstone = DATA_DIR / f".{uuid.uuid4().hex}.deleting"

        try:
            pdf_path.replace(tombstone)
        except PermissionError as exc:
            raise HTTPException(
                status_code=409,
                detail="Could not move the local PDF. Close any PDF viewers and retry.",
            ) from exc

    try:
        deleted_points = qdrant_manager.delete_document_by_filename(normalized)

    except Exception as exc:
        if tombstone is not None and tombstone.exists():
            try:
                tombstone.replace(pdf_path)
            except Exception:
                pass

        raise HTTPException(
            status_code=502,
            detail=f"Qdrant deletion failed: {exc}",
        ) from exc

    if tombstone is not None:
        tombstone.unlink(missing_ok=True)

    processed_state = read_json_file(STATE_FILE)
    processed_state.pop(normalized, None)
    write_json_file(STATE_FILE, processed_state)

    ingestion_state = read_json_file(INGESTION_STATUS_FILE)
    ingestion_state.pop(normalized, None)
    write_json_file(INGESTION_STATUS_FILE, ingestion_state)

    return DeleteDocumentResponse(
        status="deleted",
        filename=normalized,
        deleted_points=deleted_points,
        message=(
            f"Deleted {normalized} and removed {deleted_points} "
            f"indexed page(s) from '{COLLECTION_NAME}'."
        ),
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
