from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

from web_rag.models import SearchResult


class SearchError(RuntimeError):
    pass


class DuckDuckGoSearchClient:
    """Small DuckDuckGo HTML search client for demos and local prototypes."""

    endpoint = "https://duckduckgo.com/html/"

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                )
            }
        )

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        response = self.session.post(
            self.endpoint,
            data={"q": query},
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise SearchError(f"Search request failed with HTTP {response.status_code}")

        soup = BeautifulSoup(response.text, "html.parser")
        results: list[SearchResult] = []

        for node in soup.select(".result"):
            link = node.select_one(".result__a")
            if not link:
                continue
            url = self._normalize_url(link.get("href", ""))
            if not url:
                continue
            snippet_node = node.select_one(".result__snippet")
            results.append(
                SearchResult(
                    title=link.get_text(" ", strip=True),
                    url=url,
                    snippet=snippet_node.get_text(" ", strip=True) if snippet_node else "",
                )
            )
            if len(results) >= limit:
                break

        return _dedupe_results(results)

    @staticmethod
    def _normalize_url(url: str) -> str:
        if not url:
            return ""
        parsed = urlparse(url)
        if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            return unquote(target)
        return url


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    seen: set[str] = set()
    unique: list[SearchResult] = []
    for result in results:
        if result.url in seen:
            continue
        seen.add(result.url)
        unique.append(result)
    return unique
