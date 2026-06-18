from __future__ import annotations

import argparse
import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from web_rag.config import Settings
from web_rag.pipeline import WebRAGPipeline


STATIC_DIR = Path(__file__).with_name("static")


class WebRAGRequestHandler(BaseHTTPRequestHandler):
    server_version = "MiniWebRAG/0.1"

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        if parsed.path in {"", "/"}:
            self._send_static_file(STATIC_DIR / "index.html")
            return

        if parsed.path.startswith("/static/"):
            relative = unquote(parsed.path.removeprefix("/static/"))
            target = (STATIC_DIR / relative).resolve()
            if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                self._send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            self._send_static_file(target)
            return

        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "llm_enabled": bool(os.getenv("OPENAI_API_KEY"))})
            return

        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            self._send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        try:
            payload = self._read_json()
            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_error(HTTPStatus.BAD_REQUEST, "Question is required.")
                return

            urls = [str(url).strip() for url in payload.get("urls", []) if str(url).strip()]
            result_count = _bounded_int(payload.get("result_count"), default=5, minimum=1, maximum=10)
            top_k = _bounded_int(payload.get("top_k"), default=5, minimum=1, maximum=12)
            use_reranker = bool(payload.get("use_reranker", True))

            settings = Settings()
            pipeline = WebRAGPipeline(settings=settings)
            result = pipeline.run(
                question=question,
                urls=urls or None,
                result_count=result_count,
                top_k=top_k,
                use_reranker=use_reranker,
            )
            self._send_json(_rag_answer_to_json(result))
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001 - API should return useful local errors
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        return data

    def _send_static_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if value in {None, ""}:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected an integer between {minimum} and {maximum}.") from exc
    if number < minimum or number > maximum:
        raise ValueError(f"Expected an integer between {minimum} and {maximum}.")
    return number


def _rag_answer_to_json(result: Any) -> dict[str, Any]:
    return {
        "question": result.question,
        "answer": result.answer,
        "sources": [
            {
                "title": source.title,
                "url": source.url,
                "snippet": source.snippet,
            }
            for source in result.sources
        ],
        "retrieved": [
            {
                "score": item.score,
                "id": item.chunk.id,
                "title": item.chunk.title,
                "url": item.chunk.url,
                "text": item.chunk.text,
                "source_rank": item.chunk.source_rank,
                "metadata": item.chunk.metadata,
            }
            for item in result.retrieved
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Mini Web RAG browser app.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), WebRAGRequestHandler)
    print(f"Mini Web RAG app running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Mini Web RAG app.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
