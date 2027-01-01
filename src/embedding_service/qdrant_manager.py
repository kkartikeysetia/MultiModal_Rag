"""Qdrant access for the multimodal document RAG application."""
from __future__ import annotations
import os
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance, FieldCondition, Filter, MatchValue,
    PointStruct, VectorParams, PayloadSchemaType,
)


class QdrantManager:
    def __init__(self, url: str | None = None, path: str | None = None,
             collection_name: str = "multimodal_documents") -> None:
        self.client = (
            QdrantClient(path=path)
            if path
            else QdrantClient(
                url=url or os.getenv("QDRANT_URL", "http://localhost:6333"),
                api_key=os.getenv("QDRANT_API_KEY") or None,
            )
        )
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        """Create a collection if absent; never delete/recreate on mismatch."""
        if vector_size <= 0:
            raise ValueError(f"Invalid vector size: {vector_size}")
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            print(f"Created Qdrant collection '{self.collection_name}' ({vector_size} dimensions).")
            return
        info = self.client.get_collection(self.collection_name)
        config = info.config.params.vectors
        if hasattr(config, "size"):
            existing_size = config.size
        elif isinstance(config, dict):
            first_config = config.get("") or next(iter(config.values()), None)
            existing_size = getattr(first_config, "size", None)
        else:
            existing_size = None
        if existing_size != vector_size:
            raise RuntimeError(
                f"Collection '{self.collection_name}' has vector size {existing_size}, "
                f"but the selected embedding model returned {vector_size}. No data was deleted. "
                "Use a different collection name or perform an explicit migration."
            )
        for field_name in ("source_filename", "document_id"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
                wait=True,
            )

    def insert_image_embeddings(self, embeddings: list[list[float]], base64_images: list[str],
                                metadata: list[dict[str, Any]] | None = None,
                                batch_size: int = 5) -> None:
        if len(embeddings) != len(base64_images):
            raise ValueError("Embedding and image counts do not match.")
        if not embeddings:
            return
        metadata = metadata if metadata is not None else [{} for _ in embeddings]
        if len(metadata) != len(embeddings):
            raise ValueError("Metadata and embedding counts do not match.")
        points: list[PointStruct] = []
        for index, (embedding, image_b64, page_metadata) in enumerate(zip(embeddings, base64_images, metadata), start=1):
            document_id = str(page_metadata.get("document_id", "legacy"))
            page_number = int(page_metadata.get("page_number", index))
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{page_number}"))
            points.append(PointStruct(
                id=point_id,
                vector=embedding,
                payload={"image_base64": image_b64, **page_metadata},
            ))
        for start in range(0, len(points), batch_size):
            batch = points[start:start + batch_size]
            self.client.upsert(collection_name=self.collection_name, points=batch, wait=True)
            print(f"Upserted {len(batch)} page(s) into '{self.collection_name}'.")

    def delete_document_version(self, document_id: str) -> None:
        """Delete an incomplete or superseded content version by its exact ID."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]),
            wait=True,
        )

    def delete_obsolete_document_versions(self, source_filename: str, keep_document_id: str) -> None:
        """After successful re-ingestion, delete old versions for that filename."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="source_filename", match=MatchValue(value=source_filename))],
                must_not=[FieldCondition(key="document_id", match=MatchValue(value=keep_document_id))],
            ),
            wait=True,
        )

    def list_documents(self) -> list[dict[str, Any]]:
        """Return document summaries without downloading the stored page images."""
        if not self.client.collection_exists(self.collection_name):
            return []
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["source_filename", "document_id", "page_number", "total_pages", "file_sha256"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                filename = payload.get("source_filename")
                if not filename:
                    continue
                doc_id = str(payload.get("document_id") or "legacy")
                key = (str(filename), doc_id)
                item = grouped.setdefault(key, {
                    "filename": str(filename),
                    "document_id": doc_id,
                    "page_numbers": set(),
                    "total_pages": payload.get("total_pages"),
                    "file_sha256": payload.get("file_sha256"),
                })
                page_number = payload.get("page_number")
                if page_number is not None:
                    item["page_numbers"].add(int(page_number))
                if payload.get("total_pages") is not None:
                    item["total_pages"] = int(payload["total_pages"])
                if payload.get("file_sha256"):
                    item["file_sha256"] = payload["file_sha256"]
            if next_offset is None or next_offset == offset:
                break
            offset = next_offset
        summaries = []
        for item in grouped.values():
            summaries.append({
                "filename": item["filename"],
                "document_id": item["document_id"],
                "indexed_pages": len(item["page_numbers"]),
                "total_pages": item["total_pages"],
                "file_sha256": item["file_sha256"],
            })
        return summaries

    def delete_document_by_filename(self, filename: str) -> int:
        """Delete all indexed versions belonging to one exact source filename."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        document_filter = Filter(
            must=[FieldCondition(key="source_filename", match=MatchValue(value=filename))]
        )
        count = int(self.client.count(
            collection_name=self.collection_name,
            count_filter=document_filter,
            exact=True,
        ).count)
        if count:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=document_filter,
                wait=True,
            )
        return count

    def search(self, query_embedding: list[float], limit: int = 3) -> list[dict[str, Any]]:
        result = self.client.query_points(
            collection_name=self.collection_name, query=query_embedding,
            limit=limit, with_payload=True,
        )
        pages: list[dict[str, Any]] = []
        for hit in result.points:
            payload = hit.payload or {}
            image_b64 = payload.get("image_base64")
            if not image_b64:
                continue
            pages.append({
                "image_base64": image_b64,
                "source_filename": payload.get("source_filename", "Unknown document"),
                "page_number": payload.get("page_number"),
                "document_id": payload.get("document_id"),
                "score": getattr(hit, "score", None),
            })
        return pages

    def collection_count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)
