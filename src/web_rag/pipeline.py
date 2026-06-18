from __future__ import annotations

from web_rag.chunking import chunk_documents
from web_rag.config import Settings
from web_rag.embeddings import HashingEmbedder
from web_rag.fetch import PageFetcher
from web_rag.llm import AnswerGenerator
from web_rag.models import Document, RAGAnswer, SearchResult
from web_rag.rerank import LexicalReranker
from web_rag.search import DuckDuckGoSearchClient
from web_rag.vector_store import InMemoryVectorStore


class WebRAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        search_client: DuckDuckGoSearchClient | None = None,
        fetcher: PageFetcher | None = None,
        embedder: HashingEmbedder | None = None,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.search_client = search_client or DuckDuckGoSearchClient(timeout=self.settings.request_timeout)
        self.fetcher = fetcher or PageFetcher(timeout=self.settings.request_timeout)
        self.embedder = embedder or HashingEmbedder()
        self.answer_generator = answer_generator or AnswerGenerator(
            model=self.settings.openai_model,
            api_key=self.settings.openai_api_key,
        )
        self.reranker = LexicalReranker()

    def run(
        self,
        question: str,
        urls: list[str] | None = None,
        result_count: int | None = None,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> RAGAnswer:
        search_results = self._resolve_sources(question, urls, result_count or self.settings.search_results)
        documents = self._fetch_documents(search_results)
        chunks = chunk_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )

        store = InMemoryVectorStore(self.embedder)
        store.add_chunks(chunks)
        retrieved = store.search(question, top_k=top_k or self.settings.top_k)
        if use_reranker:
            retrieved = self.reranker.rerank(question, retrieved)

        answer = self.answer_generator.answer(question, retrieved)
        cited_sources = _sources_from_retrieved(retrieved, search_results)
        return RAGAnswer(question=question, answer=answer, sources=cited_sources, retrieved=retrieved)

    def _resolve_sources(
        self,
        question: str,
        urls: list[str] | None,
        result_count: int,
    ) -> list[SearchResult]:
        if urls:
            return [SearchResult(title=url, url=url) for url in urls]
        return self.search_client.search(question, limit=result_count)

    def _fetch_documents(self, results: list[SearchResult]) -> list[Document]:
        documents: list[Document] = []
        for result in results:
            document = self.fetcher.fetch(result)
            if document:
                documents.append(document)
        return documents


def _sources_from_retrieved(
    retrieved: list,
    search_results: list[SearchResult],
) -> list[SearchResult]:
    by_url = {result.url: result for result in search_results}
    sources: list[SearchResult] = []
    seen: set[str] = set()
    for item in retrieved:
        url = item.chunk.url
        if url in seen:
            continue
        seen.add(url)
        sources.append(by_url.get(url, SearchResult(title=item.chunk.title, url=url)))
    return sources
