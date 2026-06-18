from __future__ import annotations

import os
import re

from web_rag.embeddings import tokenize
from web_rag.models import RetrievedChunk


class AnswerGenerator:
    def __init__(self, model: str = "gpt-4.1-mini", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

    def answer(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        if self.api_key:
            generated = self._openai_answer(question, retrieved)
            if generated:
                return generated
        return self._extractive_answer(question, retrieved)

    def _openai_answer(self, question: str, retrieved: list[RetrievedChunk]) -> str | None:
        try:
            from openai import OpenAI
        except ImportError:
            return None

        context = format_context(retrieved)
        prompt = (
            "Answer the user question using only the provided web context. "
            "Cite sources inline with bracketed numbers like [1]. "
            "If the context is insufficient, say what is missing.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}"
        )

        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a careful Web RAG assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or None

    def _extractive_answer(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return "I could not find enough relevant web content to answer the question."

        query_terms = set(tokenize(question))
        sentences: list[tuple[float, int, str]] = []

        for citation_index, item in enumerate(retrieved, start=1):
            for sentence in split_sentences(item.chunk.text):
                terms = set(tokenize(sentence))
                overlap = len(query_terms & terms)
                if overlap == 0 and len(sentence) < 80:
                    continue
                score = overlap + item.score
                sentences.append((score, citation_index, sentence))

        sentences.sort(key=lambda row: row[0], reverse=True)
        selected = sentences[:4]
        if not selected:
            selected = [(item.score, index, item.chunk.text[:280]) for index, item in enumerate(retrieved[:3], start=1)]

        parts = [f"{sentence.strip()} [{citation_index}]" for _, citation_index, sentence in selected]
        return " ".join(parts)


def format_context(retrieved: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(retrieved, start=1):
        blocks.append(
            f"[{index}] {item.chunk.title}\n"
            f"URL: {item.chunk.url}\n"
            f"Score: {item.score:.3f}\n"
            f"{item.chunk.text}"
        )
    return "\n\n".join(blocks)


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
