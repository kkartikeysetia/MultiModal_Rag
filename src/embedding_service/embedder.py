"""Gemini Embedding 2 client with bounded retry for transient quota errors."""

from __future__ import annotations

import os
import random
import time
from typing import Any

from google import genai
from PIL import Image


class GeminiEmbedder:
    def __init__(self, model_name: str = "gemini-embedding-2") -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def _embed(self, contents: Any, max_retries: int, initial_backoff: float, label: str) -> list[float]:
        for attempt in range(max_retries):
            try:
                result = self.client.models.embed_content(
                    model=self.model_name,
                    contents=contents,
                )
                if not result.embeddings or not result.embeddings[0].values:
                    raise RuntimeError(f"Gemini returned an empty embedding for {label}.")
                return list(result.embeddings[0].values)
            except Exception as exc:
                message = str(exc).upper()
                is_rate_limit = "429" in message or "RESOURCE_EXHAUSTED" in message or "RATE LIMIT" in message
                if not is_rate_limit or attempt == max_retries - 1:
                    raise
                wait_seconds = min(initial_backoff * (2 ** attempt), 30.0) + random.uniform(0.2, 0.8)
                print(
                    f"Gemini rate limit while embedding {label}. "
                    f"Retrying in {wait_seconds:.1f}s ({attempt + 1}/{max_retries - 1} retries left)."
                )
                time.sleep(wait_seconds)
        raise RuntimeError(f"Embedding failed for {label} after {max_retries} attempts.")

    def embed_image(self, image: Image.Image, max_retries: int = 5, initial_backoff: float = 3.0) -> list[float]:
        print(f"Embedding page image using {self.model_name}...")
        return self._embed(image, max_retries, initial_backoff, "PDF page image")

    def embed_text(self, text: str, max_retries: int = 5, initial_backoff: float = 2.0) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty.")
        print(f"Embedding query text using {self.model_name}...")
        return self._embed(text.strip(), max_retries, initial_backoff, "query text")
