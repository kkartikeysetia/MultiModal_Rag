"""Command-line query helper for the local multimodal RAG collection."""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.embedding_service.embedder import GeminiEmbedder
from src.embedding_service.qdrant_manager import QdrantManager
from src.generation_service.gemini_rag_llm import GeminiRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the indexed multimodal PDF documents.")
    parser.add_argument("question", help="Question to ask about the indexed documents.")
    parser.add_argument("--limit", type=int, default=3, help="Number of page images to retrieve (1-10).")
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10")

    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing from the project-root .env file.")

    collection = os.getenv("COLLECTION_NAME", "multimodal_documents")
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    with urllib.request.urlopen(f"{qdrant_url.rstrip('/')}/healthz", timeout=2.0) as response:
        if response.status != 200:
            raise SystemExit("Qdrant health check failed.")

    manager = QdrantManager(url=qdrant_url, collection_name=collection)
    embedder = GeminiEmbedder(model_name=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"))
    rag = GeminiRAG(model_name=os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite"))

    query_embedding = embedder.embed_text(args.question)
    pages = manager.search(query_embedding, limit=args.limit)
    if not pages:
        print("No matching page images found. Check that the PDF watcher completed ingestion.")
        return
    print(f"Retrieved {len(pages)} page(s):")
    for page in pages:
        print(f" - {page.get('source_filename')} | page {page.get('page_number')} | score={page.get('score')}")
    print("\nAnswer:\n")
    print(rag.answer_question(args.question, pages))


if __name__ == "__main__":
    main()
