from __future__ import annotations

import hashlib
import re

from web_rag.models import Chunk, Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source_rank, document in enumerate(documents, start=1):
        for index, text in enumerate(chunk_text(document.text, chunk_size, overlap), start=1):
            digest = hashlib.sha1(f"{document.url}:{index}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
            chunks.append(
                Chunk(
                    id=digest,
                    url=document.url,
                    title=document.title,
                    text=text,
                    source_rank=source_rank,
                    metadata={"chunk_index": str(index)},
                )
            )
    return chunks


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    paragraphs = [paragraph.strip() for paragraph in text.splitlines() if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if not current:
            current = paragraph
            continue

        if len(current) + 1 + len(paragraph) <= chunk_size:
            current = f"{current}\n{paragraph}"
            continue

        chunks.extend(_split_long_block(current, chunk_size))
        current = _tail(current, overlap)
        current = f"{current}\n{paragraph}".strip() if current else paragraph

    if current:
        chunks.extend(_split_long_block(current, chunk_size))

    return [chunk for chunk in chunks if chunk.strip()]


def _split_long_block(text: str, chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(sentence[i : i + chunk_size].strip() for i in range(0, len(sentence), chunk_size))
            continue
        if len(current) + 1 + len(sentence) <= chunk_size:
            current = f"{current} {sentence}".strip()
        else:
            chunks.append(current.strip())
            current = sentence
    if current:
        chunks.append(current.strip())
    return chunks


def _tail(text: str, max_chars: int) -> str:
    if max_chars == 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[-max_chars:].split("\n", 1)[-1].strip()
