# Multimodal RAG Assistant

A multimodal retrieval-augmented generation application that renders PDF pages as images, embeds them with Gemini Embedding 2, retrieves relevant page images from Qdrant, and uses a vision-capable Gemini model to answer questions with filename/page citations.

## Local development on Windows 11

### Requirements

- Python 3.12
- `uv`
- Docker Desktop with the WSL 2 Linux engine running
- Poppler for Windows (`pdfinfo` and `pdftoppm` must work in a fresh PowerShell window)
- A Gemini API key

Ubuntu is not required when using PowerShell. The local development workflow runs Python on Windows and uses Docker only for Qdrant.

### Configure

1. Copy `.env.example` to `.env`.
2. Put your Gemini API key in `.env`. Never commit or share this file.
3. Keep PDFs directly under `data/`; `data/archive/` is excluded from watcher scans.
4. Keep `qdrant_storage/` and `data/` out of Git.

### Start the local stack

Open three PowerShell terminals. In every terminal, first run:

```powershell
cd "E:\MultiModal_Rag\MultiModal_Rag"
```

Start Qdrant once (either terminal):

```powershell
docker compose up -d qdrant
Invoke-RestMethod http://localhost:6333/healthz
```

Terminal 1 — PDF watcher:

```powershell
uv run python -u watcher.py
```

Terminal 2 — FastAPI:

```powershell
uv run uvicorn src.generation_service.app:app --host 127.0.0.1 --port 8080 --reload
```

Terminal 3 — UI:

```powershell
uv run python -m http.server 5500 --directory UI
```

Open `http://127.0.0.1:5500`. API docs are at `http://127.0.0.1:8080/docs`.

### Data and safety behaviour

- Qdrant collection defaults to `multimodal_documents`; override with `COLLECTION_NAME` if needed.
- Existing collections are never deleted automatically. A vector-size mismatch raises an error with instructions instead of deleting data.
- Every ingested page includes `document_id`, `source_filename`, `page_number`, `total_pages`, and `file_sha256` metadata.
- The watcher renders and embeds one page at a time to limit RAM use.
- New/changed files are detected with modification time, size and SHA-256. A new content version is fully ingested before older versions of that same filename are deleted.
- On an incomplete ingestion, points belonging to the incomplete content version are removed and the watcher retries on its next scan.
- `/upload` saves PDFs locally into `data/`; the watcher ingests them on its next five-second scan. No AWS account is needed for local mode.
- S3/SQS ingestion remains optional. The SQS worker is in the Compose `aws` profile and is not started by the normal local commands.

## Docker deployment mode (optional)

The Compose stack includes the API and a local watcher. Build and start the local Docker stack only after configuring `.env`:

```powershell
docker compose up -d --build
```

For AWS/SQS mode, configure the relevant AWS environment variables and explicitly enable the worker profile:

```powershell
docker compose --profile aws up -d --build
```

## Free-tier note

Gemini Embedding 2 and Gemini 3.5 Flash-Lite have free-tier availability shown on Google's pricing page, subject to model access and rate limits. Free-tier content may be used to improve Google's products; use public or synthetic PDFs rather than confidential documents.

## Useful checks

```powershell
docker ps --filter "name=qdrant-db"
Invoke-RestMethod http://localhost:6333/healthz
Invoke-RestMethod http://127.0.0.1:8080/health
```
