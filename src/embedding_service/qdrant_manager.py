"""Qdrant access for the multimodal document RAG application.

The manager deliberately never deletes/recreates a collection when dimensions
mismatch. This protects existing user data from accidental loss.
"""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


class QdrantManager:
    def __init__(
        self,
        url: str | None = None,
        path: str | None = None,
        collection_name: str = "multimodal_documents",
    ) -> None:
        if path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(url=url or "http://localhost:6333")
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection, or fail safely if its vector size differs."""
        if vector_size <= 0:
            raise ValueError(f"Invalid vector size: {vector_size}")

        if not self.client.collection_exists(self.collection_name):
            print(
                f"Creating Qdrant collection '{self.collection_name}' "
                f"with vector size {vector_size}..."
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            return

        info = self.client.get_collection(self.collection_name)
        config = info.config.params.vectors
        if hasattr(config, "size"):
            existing_size = config.size
        elif isinstance(config, dict):
            # Supports both named and unnamed vector configurations.
            first_config = config.get("") or next(iter(config.values()), None)
            existing_size = getattr(first_config, "size", None)
        else:
            existing_size = None

        if existing_size != vector_size:
            raise RuntimeError(
                f"Collection '{self.collection_name}' already exists with vector size "
                f"{existing_size}; the current embedding model returned {vector_size}. "
                "No collection was deleted. Use a new collection name or explicitly "
                "migrate the existing collection after backing it up."
            )

    def insert_image_embeddings(
        self,
        embeddings: list[list[float]],
        base64_images: list[str],
        metadata: list[dict[str, Any]] | None = None,
        batch_size: int = 5,
    ) -> None:
        """Upsert page embeddings and their image/source metadata."""
        if len(embeddings) != len(base64_images):
            raise ValueError("Embedding and image counts do not match.")
        if not embeddings:
            return
        if metadata is None:
            metadata = [{} for _ in embeddings]
        if len(metadata) != len(embeddings):
            raise ValueError("Metadata and embedding counts do not match.")

        points: list[PointStruct] = []
        for embedding, image_b64, page_metadata in zip(embeddings, base64_images, metadata):
            document_id = str(page_metadata.get("document_id", "legacy"))
            page_number = int(page_metadata.get("page_number", len(points) + 1))
            # Deterministic ID means retrying the same document version/page updates
            # the existing point instead of creating another duplicate.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{page_number}"))
            payload = {
                "image_base64": image_b64,
                **page_metadata,
            }
            points.append(PointStruct(id=point_id, vector=embedding, payload=payload))

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=self.collection_name, points=batch, wait=True)
            print(f"Upserted {len(batch)} page(s) into '{self.collection_name}'.")

    def delete_document_version(self, document_id: str) -> None:
        """Delete all pages for one exact content version (used after failed ingestion)."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
            wait=True,
        )

    def delete_obsolete_document_versions(self, source_filename: str, keep_document_id: str) -> None:
        """After a successful re-ingestion, remove older versions of the same filename."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="source_filename", match=MatchValue(value=source_filename))],
                must_not=[FieldCondition(key="document_id", match=MatchValue(value=keep_document_id))],
            ),
            wait=True,
        )

    def search(self, query_embedding: list[float], limit: int = 3) -> list[dict[str, Any]]:
        """Return page images together with their document/page provenance."""
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )
        pages: list[dict[str, Any]] = []
        for hit in result.points:
            payload = hit.payload or {}
            image_b64 = payload.get("image_base64")
            if not image_b64:
                continue
            pages.append(
                {
                    "image_base64": image_b64,
                    "source_filename": payload.get("source_filename", "Unknown document"),
                    "page_number": payload.get("page_number"),
                    "document_id": payload.get("document_id"),
                    "score": getattr(hit, "score", None),
                }
            )
        return pages

    def collection_count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)
