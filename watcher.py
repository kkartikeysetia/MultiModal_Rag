"""Local PDF watcher: render pages, embed them, and upsert into Qdrant."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.embedding_service.document_processor import image_to_base64, iter_pdf_pages, get_pdf_page_count
from src.embedding_service.embedder import GeminiEmbedder
from src.embedding_service.qdrant_manager import QdrantManager

DATA_DIR = PROJECT_ROOT / "data"
STATE_FILE = DATA_DIR / ".processed_files.json"
INGESTION_STATUS_FILE = DATA_DIR / ".ingestion_status.json"
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "multimodal_documents")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
PDF_DPI = int(os.getenv("PDF_DPI", "110"))
PDF_MAX_DIM = int(os.getenv("PDF_MAX_DIM", "1400"))
EMBEDDING_PAUSE_SECONDS = float(os.getenv("EMBEDDING_PAUSE_SECONDS", "1"))


def load_processed_state() -> dict[str, Any]:
    if not STATE_FILE.exists():
        return {}
    try:
        with STATE_FILE.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        return state if isinstance(state, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: Could not read processing state ({exc}); starting with empty state.")
        return {}


def save_processed_state(state: dict[str, Any]) -> None:
    """Write atomically so an interrupted process cannot corrupt the state file."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_FILE.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
    temporary.replace(STATE_FILE)



def load_ingestion_status() -> dict[str, Any]:
    if not INGESTION_STATUS_FILE.exists():
        return {}
    try:
        with INGESTION_STATUS_FILE.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def update_ingestion_status(filename: str, **values: Any) -> None:
    status = load_ingestion_status()
    status[filename] = {**status.get(filename, {}), **values, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    temporary = INGESTION_STATUS_FILE.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)
    temporary.replace(INGESTION_STATUS_FILE)

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def init_qdrant_manager() -> QdrantManager:
    try:
        with urllib.request.urlopen(f"{QDRANT_URL.rstrip('/')}/healthz", timeout=2.0) as response:
            if response.status == 200:
                print(f"Connected to Qdrant server: {QDRANT_URL}")
                return QdrantManager(url=QDRANT_URL, collection_name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant is not reachable at {QDRANT_URL}. Start Docker with 'docker compose up -d qdrant'."
        ) from exc
    raise RuntimeError(f"Qdrant health check failed at {QDRANT_URL}.")


def ingest_pdf(pdf_path: Path, qdrant_manager: QdrantManager, embedder: GeminiEmbedder) -> dict[str, Any]:
    """Ingest a PDF one page at a time; promote the new version only on success."""
    filename = pdf_path.name
    file_hash = file_sha256(pdf_path)
    document_id = hashlib.sha256(f"{filename}\0{file_hash}".encode("utf-8")).hexdigest()  # Stable per filename + content version.
    total_pages = get_pdf_page_count(str(pdf_path))
    if total_pages <= 0:
        raise ValueError(f"Could not read any pages from '{filename}'. Check that it is a valid, unencrypted PDF.")

    print(f"\n--- Ingesting {filename} ({total_pages} pages) ---")
    processed_pages = 0
    collection_ready = False
    update_ingestion_status(
        filename, status="processing", pages_completed=0, total_pages=total_pages,
        file_sha256=file_hash, document_id=document_id, error=None,
    )

    try:
        for page_number, reported_total, page_image in iter_pdf_pages(
            str(pdf_path), dpi=PDF_DPI, max_dim=PDF_MAX_DIM
        ):
            print(f"Embedding page {page_number}/{reported_total}...")
            embedding = embedder.embed_image(page_image)
            if not collection_ready:
                # This creates the new collection only if needed. It NEVER drops an existing one.
                qdrant_manager.ensure_collection(vector_size=len(embedding))
                collection_ready = True

            metadata = {
                "document_id": document_id,
                "source_filename": filename,
                "page_number": page_number,
                "total_pages": total_pages,
                "file_sha256": file_hash,
            }
            qdrant_manager.insert_image_embeddings(
                [embedding], [image_to_base64(page_image)], [metadata], batch_size=1
            )
            processed_pages += 1
            update_ingestion_status(
                filename, status="processing", pages_completed=processed_pages,
                total_pages=total_pages, file_sha256=file_hash, document_id=document_id, error=None,
            )
            del page_image
            if EMBEDDING_PAUSE_SECONDS > 0:
                time.sleep(EMBEDDING_PAUSE_SECONDS)

        if processed_pages != total_pages:
            raise RuntimeError(
                f"Only {processed_pages} of {total_pages} pages were converted and embedded. "
                "The file will not be marked as processed; check Poppler and retry."
            )

        # Keep old pages available until all pages of the new version are safely upserted.
        qdrant_manager.delete_obsolete_document_versions(filename, document_id)
        update_ingestion_status(
            filename, status="indexed", pages_completed=processed_pages, total_pages=total_pages,
            file_sha256=file_hash, document_id=document_id, error=None,
        )
        print(f"Successfully ingested {filename}: {processed_pages} page(s) into '{COLLECTION_NAME}'.")
        return {
            "mtime": pdf_path.stat().st_mtime,
            "size": pdf_path.stat().st_size,
            "sha256": file_hash,
            "document_id": document_id,
            "pages": processed_pages,
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:
        update_ingestion_status(
            filename, status="failed", pages_completed=processed_pages, total_pages=total_pages,
            file_sha256=file_hash, document_id=document_id, error=str(exc)[:1000],
        )
        # Remove this incomplete content version; keep the previous complete version intact.
        if collection_ready:
            try:
                qdrant_manager.delete_document_version(document_id)
            except Exception as cleanup_error:
                print(f"WARNING: Could not clean incomplete version {document_id}: {cleanup_error}")
        raise


def check_and_process_folder(qdrant_manager: QdrantManager, embedder: GeminiEmbedder) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state = load_processed_state()
    changed = False

    # Only direct child PDFs are watched. data/archive is intentionally excluded.
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        try:
            stat = pdf_path.stat()
            previous = state.get(pdf_path.name, {})
            if previous.get("mtime") == stat.st_mtime and previous.get("size") == stat.st_size:
                continue

            current_hash = file_sha256(pdf_path)
            if previous.get("sha256") == current_hash:
                # The timestamp changed but the file content did not.
                previous.update({"mtime": stat.st_mtime, "size": stat.st_size})
                state[pdf_path.name] = previous
                changed = True
                continue

            print(f"New or changed PDF detected: {pdf_path.name}")
            state[pdf_path.name] = ingest_pdf(pdf_path, qdrant_manager, embedder)
            changed = True
        except Exception as exc:
            print(f"ERROR processing '{pdf_path.name}': {exc}")
            # Do not update the state on failure; next scan retries it.

    if changed:
        save_processed_state(state)


def main() -> None:
    print("=" * 64)
    print("Starting Multimodal RAG PDF Watcher")
    print(f"Data folder: {DATA_DIR}")
    print(f"Qdrant: {QDRANT_URL}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("=" * 64)

    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing. Add it to the project-root .env file.")

    try:
        qdrant_manager = init_qdrant_manager()
        embedder = GeminiEmbedder(model_name=EMBEDDING_MODEL)
    except Exception as exc:
        raise SystemExit(f"Watcher initialization failed: {exc}") from exc

    print("Initial scan starting...")
    check_and_process_folder(qdrant_manager, embedder)
    print("Initial scan complete. Watching for new or changed PDFs every 5 seconds. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(5)
            check_and_process_folder(qdrant_manager, embedder)
    except KeyboardInterrupt:
        print("\nWatcher stopped by user.")


if __name__ == "__main__":
    main()
