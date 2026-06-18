from __future__ import annotations

from dataclasses import dataclass

from web_rag.embeddings import HashingEmbedder
from web_rag.models import Chunk, RetrievedChunk


@dataclass(frozen=True)
class StoredVector:
    chunk: Chunk
    vector: list[float]


class InMemoryVectorStore:
    def __init__(self, embedder: HashingEmbedder) -> None:
        self.embedder = embedder
        self._items: list[StoredVector] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        vectors = self.embedder.embed_many([chunk.text for chunk in chunks])
        self._items.extend(StoredVector(chunk=chunk, vector=vector) for chunk, vector in zip(chunks, vectors))

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed(query)
        scored = [
            RetrievedChunk(chunk=item.chunk, score=cosine_similarity(query_vector, item.vector))
            for item in self._items
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right))
