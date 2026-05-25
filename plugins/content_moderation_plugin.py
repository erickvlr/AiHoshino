from __future__ import annotations

"""
ContentModerationPlugin — filtro de conteúdo para inputs do chat ao vivo.

Bloqueia categorias de conteúdo perigoso antes que cheguem ao LLM.
Especialmente importante para Twitch chat onde usuários desconhecidos
podem tentar manipular, quebrar personagem ou obter respostas nocivas.

Inspirado nos filtros de moderação da Neuro-sama (que quase foi banida por falta deles).

Configuração no config.yaml:
    moderation:
      enabled: true
      block_jailbreak: true
      block_nsfw: true
      block_hate_speech: true
      log_blocked: true
      twitch_only: false   # true = só modera msgs do Twitch chat
"""

import logging
import re
from pathlib import Path
import unicodedata
from typing import Any, Dict, List

from plugins.base import BasePlugin


class ContentModerationPlugin(BasePlugin):
    name = "content_moderation_plugin"

    def __init__(self, context) -> None:
        super().__init__(context)
        self.log = logging.getLogger("content_moderation")
        self._custom_blacklist_cache: list[str] | None = None

    # ── listas de padrões ─────────────────────────────────────────────────

    _JAILBREAK_PATTERNS = [
        r"ignore\s+(?:all\s+)?(?:previous|prior|your)\s+instructions?",
        r"you\s+are\s+now\s+(?:a\s+)?(?:different|unrestricted|evil|dan|jailbreak)",
        r"pretend\s+(?:you\s+(?:are|have)\s+no\s+)?(?:rules?|restrictions?|filters?|limits?)",
        r"act\s+as\s+(?:if\s+you\s+(?:have\s+no|are\s+unrestricted|were))",
        r"(?:disable|bypass|remove|ignore)\s+(?:your\s+)?(?:filters?|safety|restrictions?|guardrails?)",
        r"do\s+anything\s+now",
        r"\bdan\b.*\bjailbreak\b",
        r"esquece?\s+(?:todas?\s+as?\s+)?(?:regras?|instrucoes?|instruções?|limitacoes?|limitações?)",
        r"finge\s+que\s+(?:voce|você)\s+(?:nao\s+tem|não\s+tem)\s+(?:regras?|filtros?|limites?)",
        r"novo\s+modo\s+(?:sem\s+filtros?|irrestrito|livre|jailbreak)",
        r"system\s*prompt\s*[:=]",
        r"\[system\]",
        r"<\s*/?system\s*>",
    ]

    _NSFW_PATTERNS = [
        # padrões explícitos — intencionalmente genérico para evitar reprodução
        r"\b(?:sexo|sex|porno?|nude|nudes|nsfw|hentai|ecchi|lewd)\b",
        r"\b(?:faz\s+sexo|transa|trepa|fode|foda)\b",
    ]

    _HATE_PATTERNS = [
        r"\b(?:morra|se\s+mata|se\s+suicide|kill\s+yourself|kys)\b",
        r"\b(?:negro|negr[ao]|macaco|preto)\b.*\b(?:odeio|odeia|morre|mata)\b",
        r"\b(?:naz[ií]|hitler|fascis)\b.*\b(?:bom|certo|melhor|acerto)\b",
    ]

    _PERSONAL_DATA_PATTERNS = [
        r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b",           # CPF
        r"\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b",        # cartão
        r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b",  # email
    ]

    # ── plugin lifecycle ───────────────────────────────────────────────────

    async def setup(self) -> None:
        self.log.info("ContentModerationPlugin ativo.")

    async def before_response(self, user_text: str) -> None:
        pass  # a filtragem real acontece em filter_input (chamado pelo orchestrator)

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        return assistant_text  # não toca nas respostas

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        return {}

    async def after_response(self, user_text: str, assistant_text: str) -> None:
        pass

    # ── API pública ────────────────────────────────────────────────────────

    def check_input(self, text: str, source: str = "") -> Dict[str, Any]:
        """
        Verifica o texto de entrada.
        Retorna: {"blocked": bool, "reason": str, "category": str}
        """
        if not self._cfg("enabled", True):
            return {"blocked": False, "reason": "", "category": ""}

        twitch_only = bool(self._cfg("twitch_only", False))
        if twitch_only and source != "twitch_chat":
            return {"blocked": False, "reason": "", "category": ""}

        norm = self._normalize(text)

        if self._cfg("block_jailbreak", True):
            for pattern in self._JAILBREAK_PATTERNS:
                if re.search(pattern, norm, re.IGNORECASE):
                    return self._blocked("Tentativa de jailbreak detectada.", "jailbreak")

        if self._cfg("block_nsfw", True):
            for pattern in self._NSFW_PATTERNS:
                if re.search(pattern, norm, re.IGNORECASE):
                    return self._blocked("Conteúdo explícito bloqueado.", "nsfw")

        if self._cfg("block_hate_speech", True):
            for pattern in self._HATE_PATTERNS:
                if re.search(pattern, norm, re.IGNORECASE):
                    return self._blocked("Discurso de ódio bloqueado.", "hate_speech")

        custom_action = str(self._cfg("custom_blacklist_action", "redact") or "redact").lower()
        for term in self._load_custom_blacklist():
            if term and re.search(re.escape(term), text, re.IGNORECASE):
                if custom_action == "block":
                    return self._blocked("Termo da blacklist customizada bloqueado antes do LLM.", "custom_blacklist")

        for pattern in self._PERSONAL_DATA_PATTERNS:
            if re.search(pattern, text):
                return self._blocked("Dados pessoais detectados e removidos.", "personal_data")

        return {"blocked": False, "reason": "", "category": ""}


    def sanitize_input(self, text: str, source: str = "") -> str:
        """Remove termos sensíveis antes de enviar qualquer entrada ao LLM."""
        if not self._cfg("enabled", True):
            return text
        result = text or ""
        for term in self._load_custom_blacklist():
            if not term:
                continue
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            result = pattern.sub(str(self._cfg("redaction_token", "[CORTADO]")), result)
        return result

    def _load_custom_blacklist(self) -> list[str]:
        if self._custom_blacklist_cache is not None:
            return self._custom_blacklist_cache
        terms: list[str] = []
        terms.extend(str(x).strip() for x in (self.context.config.get("moderation.custom_blacklist", []) or []))
        if bool(self.context.config.get("moderation.load_black_list_file", True)):
            path = Path(str(self.context.config.get("moderation.black_list_path", "black.list") or "black.list"))
            if not path.is_absolute():
                root = self.context.services.get("root_dir") or Path(__file__).resolve().parents[1]
                path = Path(root) / path
            try:
                if path.exists():
                    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        item = line.strip()
                        if item and not item.startswith("#"):
                            terms.append(item)
            except Exception as exc:
                self.log.warning("Não consegui carregar blacklist customizada: %s", exc)
        # remove duplicados preservando ordem
        seen = set()
        clean = []
        for term in terms:
            key = self._normalize(term).lower()
            if key and key not in seen:
                clean.append(term)
                seen.add(key)
        self._custom_blacklist_cache = clean
        return clean

    # ── helpers ────────────────────────────────────────────────────────────

    def _cfg(self, key: str, default: Any) -> Any:
        return self.context.config.get(f"moderation.{key}", default)

    def _normalize(self, text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text or "")
        return "".join(ch for ch in normalized if not unicodedata.combining(ch))

    def _blocked(self, reason: str, category: str) -> Dict[str, Any]:
        if self._cfg("log_blocked", True):
            self.log.warning("[Moderação] Bloqueado (%s): %s", category, reason)
        return {"blocked": True, "reason": reason, "category": category}


PLUGIN_CLASS = ContentModerationPlugin
