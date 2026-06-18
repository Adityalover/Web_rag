from __future__ import annotations

import argparse
import sys
from textwrap import shorten

from web_rag.config import Settings
from web_rag.llm import format_context
from web_rag.pipeline import WebRAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a compact Web RAG workflow.")
    parser.add_argument("question", help="Question to answer with retrieved web context.")
    parser.add_argument("--url", action="append", default=[], help="Specific URL to use as a source. Repeatable.")
    parser.add_argument("--results", type=int, default=None, help="Number of web search results to fetch.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable lexical reranking.")
    parser.add_argument("--show-context", action="store_true", help="Print retrieved chunks after the answer.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    pipeline = WebRAGPipeline(settings=settings)

    try:
        result = pipeline.run(
            question=args.question,
            urls=args.url,
            result_count=args.results,
            top_k=args.top_k,
            use_reranker=not args.no_rerank,
        )
    except Exception as exc:  # noqa: BLE001 - CLI should surface concise failures
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nAnswer\n------")
    print(result.answer)

    print("\nSources\n-------")
    if not result.sources:
        print("No sources found.")
    for index, source in enumerate(result.sources, start=1):
        snippet = f" - {shorten(source.snippet, width=120)}" if source.snippet else ""
        print(f"[{index}] {source.title}\n    {source.url}{snippet}")

    if args.show_context:
        print("\nRetrieved Context\n-----------------")
        print(format_context(result.retrieved))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
