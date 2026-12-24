# Multimodal RAG Assistant

A PDF question-answering application that indexes **rendered page images** instead of relying on a text-only chunking pipeline. It uses Gemini Embedding 2 to embed PDF page images and user questions, Qdrant for vector search and page storage, and a vision-capable Gemini model to generate answers from the retrieved pages.

> **Live demo:** Not included in the supplied project archive. Add your verified public frontend URL here when ready.
>
> **GitHub repository:** The ZIP does not contain a Git remote URL. Add the repository URL after publishing this project.

## What it does

Upload a PDF, let the background watcher index its pages, and ask questions about the document. The API retrieves the most relevant page images and sends them, with the question and page labels, to the Gemini answer model. The response includes the answer, retrieved image previews, and filename/page references.

This is a **multimodal RAG application**, not an agent framework demo. The main pipeline uses ordinary sequential Python calls. There is no LangGraph graph, multi-agent collaboration, Human-in-the-Loop approval flow, or dedicated OCR stage in the supplied implementation.

## Features implemented

- **Visual PDF ingestion:** converts each PDF page into a JPEG image with `pdf2image` and Poppler.
- **Multimodal embeddings:** embeds each page image and each text question with Gemini Embedding 2.
- **Vector retrieval:** searches the Qdrant collection using cosine similarity and retrieves the closest page images.
- **Vision-based answers:** sends the question and retrieved page images to a Gemini model through LangChain's Google GenAI chat integration.
- **Source metadata:** stores filename, page number, page count, document version ID, and SHA-256 hash with each indexed page.
- **Document management:** upload PDFs, view ingestion/indexing status, refresh the document list, and delete a local PDF together with its indexed Qdrant points.
- **Health endpoint:** reports whether the API's Qdrant, embedding, and LLM clients initialized successfully.
- **Version-aware ingestion:** detects changed local PDFs, indexes a new content version, and removes obsolete versions only after the new version is fully indexed.
- **Optional AWS ingestion:** an SQS worker can process S3 `ObjectCreated` events for PDF objects and insert their pages into Qdrant.

## Architecture

![Multimodal RAG architecture](assets/architecture/multimodal-rag-architecture.png)

[Open the SVG architecture diagram](assets/architecture/multimodal-rag-architecture.svg)

### End-to-end workflow

#### 1. Upload and index a PDF

1. The user selects a PDF in the browser UI. The UI sends it to `POST /upload`.
2. FastAPI validates the filename, file size, and PDF header, then saves the file under `data/`. The upload endpoint does not wait for embedding to finish.
3. `watcher.py` scans direct child PDFs in `data/` every five seconds. It uses modification time and size as a quick check and SHA-256 to detect changed content when a file needs inspection.
4. `document_processor.py` renders the PDF page by page using `pdf2image` and Poppler. The page image is resized when it exceeds the configured maximum dimension.
5. `GeminiEmbedder` calls the Google GenAI SDK to create an image embedding. The watcher stores the vector, a Base64 JPEG, and page metadata through `QdrantManager`.
6. After every page is indexed successfully, the watcher removes older indexed versions for that filename and records the completed version in local JSON state files.

#### 2. Ask a question

1. The browser sends the question and requested retrieval limit to `POST /query`.
2. FastAPI validates the request with Pydantic. `GeminiEmbedder.embed_text()` creates a text embedding with the same configured Gemini embedding model.
3. `QdrantManager.search()` runs a vector similarity query and returns the closest page images and their source metadata.
4. `GeminiRAG` in `src/generation_service/gemini_rag_llm.py` builds a system message and a user message containing the question, source labels, and retrieved page images.
5. The Gemini vision model generates an answer. The API returns the answer, image previews, and structured filename/page references. The UI displays the answer beside the retrieved pages.

#### 3. Manage documents

- `GET /documents` combines local PDF files, watcher JSON state, and Qdrant metadata to report each local PDF's status.
- `DELETE /documents/{filename}` removes the local PDF and all Qdrant points stored under that exact source filename.
- `GET /health` reports client initialization and the collection point count when it can be read.

#### 4. Optional S3/SQS ingestion

When the `aws` Compose profile is enabled, `src/embedding_service/s3_worker.py` long-polls an SQS queue, reads S3 event records, downloads newly created PDF objects to a temporary file, and uses the same image-embedding/Qdrant indexing approach. The worker handles object-creation events; S3 object-deletion synchronization is not implemented in the supplied code.

## Technology stack

| Technology | Purpose in this project |
|---|---|
| Python 3.12 | Application and ingestion code. |
| FastAPI | REST API for PDF upload, question answering, document management, and health checks. |
| Uvicorn | ASGI server used to run the FastAPI application. |
| Pydantic v2 | Request and response models and field constraints. |
| Google GenAI SDK | Generates text and image embeddings through `GeminiEmbedder`. |
| Gemini Embedding 2 | Embeds rendered PDF page images and text questions into the vector space used for retrieval. |
| LangChain Google GenAI + LangChain message classes | Sends the question and retrieved page images to the Gemini chat model. The project does not use LangGraph. |
| Qdrant + `qdrant-client` | Stores page vectors and payloads and performs cosine-similarity retrieval. The code uses the Qdrant client directly. |
| `pdf2image` + Poppler | Renders each PDF page to an image. Poppler provides the PDF rendering utilities. |
| Pillow | Resizes page images and serializes them as JPEG before Base64 storage. |
| `pypdf` | Fallback for reading a PDF page count when Poppler's `pdfinfo` lookup fails. It is not used for text chunk extraction. |
| HTML, CSS, JavaScript | Static browser UI with Document Q&A, Upload PDF, and Documents tabs. |
| `marked` (CDN) | Converts Markdown answer text for display in the UI. It is not an HTML sanitizer. |
| `python-dotenv` | Loads values from the project-root `.env` file. |
| `uv` + `uv.lock` | Dependency installation and locked environment resolution. |
| Docker + Docker Compose | Containerizes the API and watcher and runs Qdrant. |
| Boto3, Amazon S3, Amazon SQS | Optional event-driven PDF ingestion path. |
| GitHub Actions, Amazon ECR, self-hosted runner | CI image build/push and EC2-side Compose deployment workflow. |

The active installation definition is `pyproject.toml` plus `uv.lock`. `src/embedding_service/requirements.txt` is a smaller legacy dependency list and does not describe every dependency needed by the full application. Some declared packages (including `langchain-groq`, `langchain-qdrant`, and `prompt-inspector-ux`) are not used by the active FastAPI request path in this archive.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/upload` | Save a PDF to the local `data/` directory. Returns before the watcher finishes indexing. |
| `POST` | `/query` | Embed a question, retrieve page images, and generate an answer. |
| `GET` | `/documents` | List local PDFs and their indexing status. |
| `DELETE` | `/documents/{filename}` | Delete one local PDF and its Qdrant points. |
| `GET` | `/health` | Check API client readiness and Qdrant point count. |

Interactive API documentation is served by FastAPI at `/docs` when the API is running.

## Storage model

There is no relational database and no SQL table schema in this project.

| Storage | What it contains |
|---|---|
| `data/*.pdf` | Uploaded local source PDFs. The watcher scans only PDFs directly inside `data/`; nested directories are not scanned. |
| Qdrant collection `multimodal_documents` | One point per indexed PDF page: vector plus payload fields such as `image_base64`, `document_id`, `source_filename`, `page_number`, `total_pages`, and `file_sha256`. |
| `data/.processed_files.json` | Local watcher state for previously processed file versions. |
| `data/.ingestion_status.json` | Per-file ingestion status, page progress, update time, and error message when a run fails. |
| `qdrant_storage/` | Persistent Qdrant storage when running Qdrant with the supplied Docker Compose configuration. |

The watcher creates a stable document version ID from the filename and SHA-256 content hash. Page point IDs are deterministic for a document version and page number. If a new version fails part-way through, the watcher attempts to remove its incomplete points and keeps the previous complete version.

## Repository structure

```text
.
├── .github/
│   └── workflows/
│       └── deploy.yml                 # Build image, push to ECR, deploy on self-hosted runner
├── assets/
│   ├── architecture/
│   │   ├── multimodal-rag-architecture.png
│   │   └── multimodal-rag-architecture.svg
│   └── screenshots/                   # Safe health-check image; add current UI captures here
├── UI/
│   ├── app.js                         # API calls, tabs, upload, Q&A, document list
│   ├── index.html                     # Static UI structure and tab sections
│   └── style.css                      # Visual styling and responsive layout
├── src/
│   ├── embedding_service/
│   │   ├── document_processor.py      # PDF page rendering and Base64 JPEG conversion
│   │   ├── embedder.py                # Gemini image/text embedding client with rate-limit retry
│   │   ├── gemini_rag_llm.py          # Older Gemini helper; not used by active API route
│   │   ├── groq_rag_llm.py            # Older Groq helper; not used by active API route
│   │   ├── main.py                    # Compatibility entry point that invokes watcher.main
│   │   ├── qdrant_manager.py          # Collection management, point upsert, search, delete, list
│   │   ├── requirements.txt           # Partial/legacy dependency list
│   │   └── s3_worker.py               # Optional S3 event / SQS ingestion worker
│   └── generation_service/
│       ├── app.py                     # FastAPI application and REST endpoints
│       ├── gemini_rag_llm.py          # Active multimodal answer-generation prompt and client
│       ├── query.py                   # Command-line query helper
│       └── validation.py              # Pydantic API request/response schemas
├── .dockerignore                      # Files excluded from Docker build context
├── .env.example                       # Environment variable template
├── .gitignore                         # Ignores secrets, local data, and vector storage
├── .python-version                    # Python version hint for uv
├── Dockerfile                         # API/worker image; installs Poppler and Python dependencies
├── docker-compose.yml                 # Qdrant, API, local watcher, optional AWS worker
├── main.py                            # Prints the local startup commands; not the API launcher
├── pyproject.toml                     # Project metadata and direct dependencies
├── run_s3_worker.sh                   # Linux shell shortcut for the S3 worker
├── run_ui.sh                          # Legacy UI shortcut (currently conflicts with API port 8080)
├── run_watcher.sh                     # Linux shell shortcut for the local watcher
├── start_qdrant.sh                    # Alternative standalone Qdrant Docker launcher
├── uv.lock                            # Locked dependency graph
└── watcher.py                         # Local folder watcher and page-by-page ingestion workflow
```

The supplied ZIP does not include automated tests, notebooks, or a separate architecture diagram. The architecture image in `assets/architecture/` was created from the code paths inspected for this README.

## Requirements

- Python 3.12 or later (the lock file is resolved for Python 3.12+).
- [`uv`](https://docs.astral.sh/uv/) for dependency management.
- Docker Desktop / Docker Engine for Qdrant.
- Poppler installed and available on `PATH` for local Windows development (`pdfinfo` and `pdftoppm` should work in a new PowerShell window).
- A Google Gemini API key with access to the configured embedding and generation models.

## Local setup (Windows PowerShell)

Run these commands from the project root.

### 1. Install dependencies and configure the environment

```powershell
uv sync
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder `GEMINI_API_KEY` with your own key. Keep `.env` private and do not commit it.

### 2. Start Qdrant

```powershell
docker compose up -d qdrant
Invoke-RestMethod http://localhost:6333/healthz
```

### 3. Start the PDF watcher

Open a new PowerShell terminal:

```powershell
uv run python -u watcher.py
```

Keep this process running. It scans the `data/` directory every five seconds.

### 4. Start the FastAPI service

Open another terminal:

```powershell
uv run uvicorn src.generation_service.app:app --host 127.0.0.1 --port 8080 --reload
```

Check the API at `http://127.0.0.1:8080/health` and open the API docs at `http://127.0.0.1:8080/docs`.

### 5. Start the static browser UI

Open a third terminal:

```powershell
uv run python -m http.server 5500 --directory UI
```

Open `http://127.0.0.1:5500` in your browser. The UI's API endpoint field should point to `http://127.0.0.1:8080`.

### 6. Use the application

1. Open **Upload PDF** and upload a PDF (the default maximum is 25 MB).
2. Keep the watcher running and wait for the document status to become `indexed` in **Documents**.
3. Open **Document Q&A**, enter a question, choose the number of reference pages (1–10), and submit it.
4. Review the answer and the retrieved page previews/source labels.

## Environment variables

The `.env.example` file is the source template. Do not paste real keys into the README.

| Variable | Default in template | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Placeholder | Required by the embedding client and Gemini answer client. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL. Docker Compose overrides it to `http://qdrant:6333` inside containers. |
| `COLLECTION_NAME` | `multimodal_documents` | Qdrant collection name. |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Model used for page-image and query-text embeddings. |
| `GEMINI_GENERATION_MODEL` | `gemini-3.5-flash-lite` | Model configured for answer generation. |
| `PDF_DPI` | `110` | Local watcher rendering resolution. |
| `PDF_MAX_DIM` | `1400` | Maximum width or height for resized page images in the local watcher. |
| `EMBEDDING_PAUSE_SECONDS` | `1` | Delay between indexed pages in the local watcher. |
| `MAX_UPLOAD_MB` | `25` | API upload-size limit. |
| `AWS_REGION` | `ap-south-1` | AWS region for the optional worker. |
| `AWS_ACCESS_KEY_ID` | Empty | Optional AWS credentials; prefer an instance/task role in a cloud environment. |
| `AWS_SECRET_ACCESS_KEY` | Empty | Optional AWS credentials; never commit a real value. |
| `S3_BUCKET_NAME` | Example placeholder | Passed by Compose to the API container; the worker reads the bucket name from each S3 event record. |
| `SQS_QUEUE_URL` | Empty | Required to start the optional SQS worker. |

The following is the credential-free template from `.env.example`:

```dotenv
GEMINI_API_KEY=replace_with_your_own_key
QDRANT_URL=http://localhost:6333
COLLECTION_NAME=multimodal_documents
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
PDF_DPI=110
PDF_MAX_DIM=1400
EMBEDDING_PAUSE_SECONDS=1
MAX_UPLOAD_MB=25
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
S3_BUCKET_NAME=multimodal-rag-documents-change-me
SQS_QUEUE_URL=
```

## Docker Compose

The supplied Compose file can run Qdrant, the FastAPI service, and the local folder watcher in containers. Configure `.env` first, then run:

```powershell
docker compose up -d --build
docker compose ps
```

The `aws` profile starts the optional SQS worker as well:

```powershell
docker compose --profile aws up -d --build
```

This profile assumes that the S3 bucket is configured to send object-created notifications to the SQS queue and that AWS credentials/permissions are available. That AWS event-source configuration is external to the supplied code.

## Deployment workflow in the repository

`.github/workflows/deploy.yml` is configured to run on pushes to the `master` branch. It:

1. Uses a GitHub-hosted Ubuntu runner to build the Docker image and push it to Amazon ECR.
2. Uses a self-hosted runner (the comments describe an EC2-hosted runner) to pull the image and run Docker Compose with the `aws` profile.

The workflow expects GitHub Actions secrets for AWS credentials/region, ECR repository name, Gemini API key, SQS queue URL, and S3 bucket settings. The archive proves that this deployment workflow is configured; it does **not** prove that a deployment is currently active or provide a verified live URL.

**Frontend deployment gap:** the Dockerfile copies `src/` and `watcher.py`, but not `UI/`; the Compose file also has no static-UI service. The GitHub Actions workflow therefore deploys the API/ingestion stack, not the browser UI. The UI must be hosted separately or added to the deployment. Also update the CORS allowlist in `src/generation_service/app.py` for the real frontend origin before a remote browser UI calls the API. The current allowlist contains only `127.0.0.1:5500` and `localhost:5500`.

## Screenshots

The screenshots supplied in the ZIP are not all safe or current enough for a public README. The old `frontend.png` omits the Documents tab that exists in the current `UI/index.html`, and `backend.png` shows an older API version and only part of the current route set. The two `backend working` screenshots use Aadhaar-related sample content, so they have intentionally not been copied into this documentation package.

The one safe diagnostic screenshot retained from the archive is the API health response:

![Existing API health check](assets/screenshots/06-api-health-check.png)

The three best screenshots for the main README should be captured from the current running app with a public or synthetic PDF:

1. `assets/screenshots/01-query-answer-with-page-references.png` - successful Q&A with the generated answer, retrieved page previews, and filename/page labels.
2. `assets/screenshots/02-document-library-indexed.png` - the Documents tab showing a PDF with all pages indexed and an `indexed` status.
3. `assets/screenshots/03-pdf-upload-success.png` - the upload tab showing a successful upload confirmation.

Also useful as supporting evidence: `assets/screenshots/04-document-qa-home.png`, `assets/screenshots/05-api-endpoints-current.png`, and `assets/screenshots/07-watcher-ingestion-success.png`. The supplied archive did not include current screenshots for these screens, so they are capture recommendations, not existing images.

## Known limitations and implementation notes

- No agents, LangGraph, LangGraph state graph, parallel agent steps, or Human-in-the-Loop approval are implemented.
- There is no dedicated OCR engine, extracted-text chunking, text splitter, or hybrid keyword search. The PDF is rendered as page images and handled through the embedding/vision path.
- There is no relational database. Qdrant stores vectors and page-image payloads; two JSON files store local watcher state.
- The local watcher scans only `data/*.pdf` directly and does not recursively scan subfolders. Its fast path skips hashing when both modification time and file size are unchanged, so a same-size replacement that preserves the exact timestamp could be missed.
- The query route returns the top requested matches (1–10) without an explicit similarity-score threshold or reranker. Retrieval quality can vary with the PDF and question.
- The generation prompt asks Gemini to cite filename/page labels, and the API separately returns structured page references. The generated prose is not passed through a separate citation-verification step.
- The optional S3 worker handles PDF object-created events; delete-event synchronization is not implemented.
- The local browser UI is not included in the Docker image or deployment workflow described above.
- There is no authentication, authorization, rate limiting, or automated test suite in the supplied archive.
- `run_ui.sh` serves the static UI on port `8080`, while FastAPI also uses port `8080`. Use the documented port `5500` command for local development unless the script is corrected.
- `UI/app.js` inserts `marked.parse()` output into `innerHTML`. Marked parses Markdown but does not sanitize HTML. Sanitize generated output (for example, with a suitable HTML sanitizer) before exposing the UI to untrusted users.

## Future improvements

1. Add automated tests for PDF upload, ingestion retries, Qdrant version replacement, query responses, and document deletion.
2. Add a safe Markdown/HTML rendering layer for model output.
3. Add authentication, authorization, rate limiting, request-size controls, and HTTPS before exposing the API publicly.
4. Deploy the static UI and configure an explicit production CORS allowlist.
5. Add retrieval evaluation, a similarity threshold, and a citation/grounding check for generated answers.
6. Add monitoring and operational handling for S3 deletion events and failed/retried queue messages.
7. Consider OCR/text extraction or hybrid retrieval only if future document types need it; it is not part of the current implementation.

## Security notes

- Never commit `.env`, cloud credentials, API keys, private PDFs, `data/`, or `qdrant_storage/`.
- Use public or synthetic PDFs for demos. Review the current Gemini API privacy and retention terms before sending confidential documents to an external model provider.
- The API has no user authentication or authorization. Do not expose it directly to the public internet as-is.
- Configure production CORS for only the real frontend origin. CORS is not a substitute for API authentication.
- Validate and sanitize generated HTML before rendering model output in the browser.
- Use least-privilege AWS permissions. Prefer instance roles over long-lived access keys on EC2 where possible.

## Interview talking points

A technically accurate summary is: **“I built a multimodal PDF RAG application. It renders PDF pages as images, embeds page images and text questions with Gemini Embedding 2, stores vectors and page-image payloads in Qdrant, retrieves relevant pages, and passes those pages to a Gemini vision model for question answering. FastAPI exposes the workflow and document-management endpoints, while a separate watcher handles local PDF ingestion.”**

Avoid describing this implementation as a LangGraph workflow, multi-agent system, OCR pipeline, parallel processing system, or production-ready service.
