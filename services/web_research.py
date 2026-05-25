from __future__ import annotations

import asyncio
import html
import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import requests


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str = ""


class WebResearchService:
    """Pesquisa web simples para a Ai usar quando host pedir informação atual.

    Não depende de API key. Usa DuckDuckGo HTML como busca primária e devolve
    títulos, links e trechos para o LLM resumir em português.
    """

    def __init__(self, config, state, event_bus=None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger("web_research")
        self.timeout = float(config.get("web_research.timeout_seconds", 12))
        self.max_results = int(config.get("web_research.max_results", 5))
        self.user_agent = str(config.get("web_research.user_agent", "Mozilla/5.0 AiHoshinoResearch/1.0"))

    async def search(self, query: str, max_results: int | None = None) -> dict[str, Any]:
        query = " ".join((query or "").split()).strip()
        if not query:
            return {"ok": False, "query": query, "results": [], "error": "consulta vazia"}
        limit = max(1, min(int(max_results or self.max_results), 10))
        return await asyncio.to_thread(self._search_sync, query, limit)

    def _search_sync(self, query: str, limit: int) -> dict[str, Any]:
        url = "https://duckduckgo.com/html/?q=" + quote_plus(query)
        headers = {"User-Agent": self.user_agent, "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.7"}
        try:
            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            results = self._parse_duckduckgo_html(response.text, limit)
            return {"ok": bool(results), "query": query, "source": "duckduckgo", "results": [r.__dict__ for r in results]}
        except Exception as exc:
            self.log.warning("Falha na pesquisa web para %r: %s", query, exc)
            return {"ok": False, "query": query, "source": "duckduckgo", "results": [], "error": str(exc)}

    def _parse_duckduckgo_html(self, page: str, limit: int) -> list[WebResult]:
        results: list[WebResult] = []
        blocks = re.findall(r'<div class="result[^"]*".*?</div>\s*</div>', page, flags=re.I | re.S)
        if not blocks:
            blocks = re.split(r'<div class="result', page, flags=re.I)[1:]
        for block in blocks:
            title_match = re.search(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.I | re.S)
            if not title_match:
                continue
            raw_url = html.unescape(title_match.group(1))
            title = self._clean_html(title_match.group(2))
            url = self._normalize_result_url(raw_url)
            snippet_match = re.search(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>', block, flags=re.I | re.S)
            snippet_raw = (snippet_match.group(1) or snippet_match.group(2)) if snippet_match else ""
            snippet = self._clean_html(snippet_raw)
            if not title or not url or "duckduckgo.com/y.js" in url:
                continue
            if any(existing.url == url for existing in results):
                continue
            results.append(WebResult(title=title[:180], url=url, snippet=snippet[:420]))
            if len(results) >= limit:
                break
        return results

    def _normalize_result_url(self, raw_url: str) -> str:
        raw_url = html.unescape(raw_url or "")
        if raw_url.startswith("//"):
            raw_url = "https:" + raw_url
        parsed = urlparse(raw_url)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
        return raw_url

    def _clean_html(self, text: str) -> str:
        text = re.sub(r"<[^>]+>", " ", text or "")
        text = html.unescape(text)
        return re.sub(r"\s+", " ", text).strip()
