from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

from plugins.base import BasePlugin


class DianaMiddlewarePlugin(BasePlugin):
    name = "diana_middleware_plugin"

    ACTION_HINTS = {
        "pisca", "sorri", "sorrindo", "ri", "rir", "respira", "suspiro", "suspira",
        "olha", "encara", "inclina", "vira", "aproxima", "afasta", "gesticula",
        "pensa", "pensando", "imagina", "imaginando", "observa", "coça", "coca",
        "levanta", "abaixa", "balanca", "balança", "acena", "pausa dramatica",
        "fica em silencio", "fica em silêncio", "fecha os olhos", "abre os olhos",
    }
    META_HINTS = {
        "pensamento", "pensamentos", "acao", "ação", "narracao", "narração",
        "entre asteriscos", "rpg", "roleplay", "emote", "stage direction",
    }

    async def setup(self) -> None:
        name = self._character_name()
        self.context.injections.upsert(
            "diana.middleware",
            self._build_prompt_rules(name),
            priority=80,
        )

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        return {
            "response_contract": (
                "Responder como fala direta da Diana. Sem acoes narradas, sem pensamento interno, "
                "sem texto entre asteriscos, sem RPG e sem inventar gestos fisicos."
            )
        }

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        return self._sanitize_response(assistant_text)

    def get_commands(self) -> List[str]:
        return ["/diana"]

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, object] | None:
        if command_name != "/diana":
            return None
        return {
            "handled": True,
            "should_speak": False,
            "response_text": (
                "Diana middleware ativo: sem asteriscos, sem narracao de acoes, "
                "sem pensamento interno e sem RPG textual."
            ),
        }

    def _character_name(self) -> str:
        char = self.context.config.character or {}
        identity_name = (char.get("identity", {}) or {}).get("name", "")
        intro = (char.get("prompt_overrides", {}) or {}).get("intro", "")
        if "Diana" in intro:
            return "Diana"
        return identity_name or "Diana"

    def _build_prompt_rules(self, name: str) -> str:
        return (
            "[DIANA MIDDLEWARE]\n"
            f"nome_publico: {name}\n"
            "contrato_de_resposta: responda somente como fala direta da personagem, em primeira pessoa quando falar de si.\n"
            "proibido: acoes narradas, gestos escritos, pensamentos internos, emotes, RPG, teatro textual e texto entre asteriscos.\n"
            "proibido_exemplos: *pisca*, **sorri**, **pensa**, (ela olha), [suspiro], 'Diana pensa que...'.\n"
            "se quiser demonstrar emocao: use escolha de palavras natural, nao descreva gesto fisico.\n"
            "se estiver incerta: diga que nao sabe ou peca contexto. Nao invente cena, postura, tela ou intencao.\n"
            "formato: frases curtas, diretas, sem prefixo 'Diana:' e sem markdown performatico."
        )

    def _sanitize_response(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""

        clean = self._remove_wrapped_stage_directions(clean)
        clean = self._remove_inline_roleplay_phrases(clean)
        clean = self._remove_stage_direction_lines(clean)
        clean = self._strip_markdown_leftovers(clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        clean = re.sub(r"\s+([,.!?;:])", r"\1", clean)
        return clean

    def _remove_wrapped_stage_directions(self, text: str) -> str:
        # Strict for voice: remove any short single/double-asterisk performance block.
        text = re.sub(r"\*\*([^*\n]{1,220})\*\*", self._drop_if_stage_direction, text)
        text = re.sub(r"(?<!\*)\*([^*\n]{1,220})\*(?!\*)", self._drop_if_stage_direction, text)
        text = re.sub(r"\[([^\]\n]{1,160})\]", self._drop_if_stage_direction, text)
        text = re.sub(r"\(([^\)\n]{1,160})\)", self._drop_if_stage_direction, text)
        return text

    def _drop_if_stage_direction(self, match: re.Match[str]) -> str:
        content = match.group(1).strip()
        normalized = self._normalize(content)
        if self._looks_like_stage_direction(normalized):
            return " "
        # Even when it is not an action, strip wrapper markers for TTS cleanliness.
        return content

    def _remove_stage_direction_lines(self, text: str) -> str:
        kept = []
        for line in text.splitlines():
            normalized = self._normalize(line)
            word_count = len(normalized.split())
            starts_like_stage = normalized.startswith((
                "diana pensa", "diana imagina", "diana observa", "ela pensa",
                "ela imagina", "ela observa", "pensamento", "acao", "narracao",
            ))
            if starts_like_stage and word_count <= 14:
                continue
            kept.append(line)
        return "\n".join(kept)

    def _remove_inline_roleplay_phrases(self, text: str) -> str:
        patterns = [
            r"\bDiana\s+(?:pensa|imagina|observa|sorri|pisca|suspira)\b[^.!?]*(?:[.!?]|$)",
            r"\b(?:eu\s+)?(?:penso|imagino)\s+que\s+estou\s+[^.!?]*(?:[.!?]|$)",
            r"\b(?:pensando|imaginando)\s+que\s+[^.!?]*(?:[.!?]|$)",
            r"\bcomo\s+se\s+eu\s+estivesse\s+[^.!?]*(?:[.!?]|$)",
        ]
        for pattern in patterns:
            text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
        return text

    def _strip_markdown_leftovers(self, text: str) -> str:
        text = text.replace("**", "").replace("*", "")
        text = re.sub(r"^\s*(Diana|IA)\s*>\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^\s*(Diana|IA)\s*:\s*", "", text, flags=re.IGNORECASE)
        return text

    def _looks_like_stage_direction(self, normalized: str) -> bool:
        if not normalized:
            return False
        if any(hint in normalized for hint in self.META_HINTS):
            return True
        if any(hint in normalized for hint in self.ACTION_HINTS):
            return True
        if normalized.startswith(("ela ", "diana ", "eu ")) and any(hint in normalized for hint in self.ACTION_HINTS):
            return True
        if len(normalized.split()) <= 8 and any(hint in normalized for hint in self.ACTION_HINTS):
            return True
        return False

    def _normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKD", text or "")
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        return re.sub(r"\s+", " ", text.lower()).strip()


PLUGIN_CLASS = DianaMiddlewarePlugin
