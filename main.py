"""Project entry-point guidance.

Run the ingestion watcher, FastAPI server, and static UI using the commands in
README.md. This file is intentionally not an application launcher.
"""

if __name__ == "__main__":
    print("Multimodal RAG project")
    print("Start the PDF watcher: uv run python -u watcher.py")
    print("Start the API: uv run uvicorn src.generation_service.app:app --host 127.0.0.1 --port 8080 --reload")
    print("Start the UI: uv run python -m http.server 5500 --directory UI")
