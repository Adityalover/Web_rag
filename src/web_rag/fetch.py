from __future__ import annotations

import re
from html import unescape

import requests
from bs4 import BeautifulSoup

from web_rag.models import Document, SearchResult


class PageFetcher:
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

    def fetch(self, result: SearchResult) -> Document | None:
        try:
            response = self.session.get(result.url, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException:
            return None

        content_type = response.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            return None

        text, title = extract_readable_text(response.text)
        if not text:
            return None

        return Document(url=result.url, title=title or result.title, text=text)


def extract_readable_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "form", "header", "footer", "nav"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    content_nodes = soup.select("main, article")
    if not content_nodes:
        content_nodes = [soup.body or soup]

    parts: list[str] = []
    for root in content_nodes:
        for node in root.find_all(["h1", "h2", "h3", "p", "li"]):
            text = node.get_text(" ", strip=True)
            if len(text) >= 40 or node.name in {"h1", "h2", "h3"}:
                parts.append(text)

    cleaned = normalize_whitespace("\n".join(parts))
    return cleaned, unescape(title)


def normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)
