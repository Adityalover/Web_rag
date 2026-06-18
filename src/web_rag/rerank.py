from __future__ import annotations

from web_rag.embeddings import tokenize
from web_rag.models import RetrievedChunk


class LexicalReranker:
    """Optional reranker that boosts chunks sharing important query terms."""

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        query_terms = set(tokenize(query))
        if not query_terms:
            return chunks

        reranked: list[RetrievedChunk] = []
        for item in chunks:
            chunk_terms = set(tokenize(item.chunk.text))
            overlap = len(query_terms & chunk_terms) / max(len(query_terms), 1)
            source_boost = 1.0 / max(item.chunk.source_rank, 1)
            score = (item.score * 0.75) + (overlap * 0.2) + (source_boost * 0.05)
            reranked.append(RetrievedChunk(chunk=item.chunk, score=score))

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked
