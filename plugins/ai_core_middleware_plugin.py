from __future__ import annotations

import re
import time
import unicodedata
from collections import deque
from typing import Any, Dict, List

from constants import AIKO_CONSTANT_DIRECTIVES
from plugins.base import BasePlugin


class AiCoreMiddlewarePlugin(BasePlugin):
    """Middleware único da Ai.

    Consolida o antigo ai_middleware, ayko_social, diana_middleware e regras de persona.
    O constant.py guarda a personalidade fixa; este plugin só calcula estado dinâmico,
    ritmo, anti-repetição, sanização e instruções operacionais para Discord/autonomia.
    """

    name = "ai_core_middleware_plugin"

    LOW_EFFORT_HINTS = {"oi", "olá", "ola", "eae", "kk", "kkk", "rs", "ata", "blz", "ok", "hm", "teste"}
    OFFENSIVE_HINTS = {"burra", "lixo", "idiota", "inútil", "inutil", "merda"}
    EXPAND_TRIGGERS = {"explica", "explique", "detalha", "analisa", "desenvolve", "argumenta", "me ensina", "passo a passo", "aprofunda", "com profundidade"}
    COMPRESS_TRIGGERS = {"resume", "resuma", "simplifica", "curto", "em uma frase", "direto", "objetivo", "sem enrolar", "rápido", "rapido"}
    TECH_WORDS = {"código", "codigo", "python", "bug", "erro", "api", "prompt", "llm", "modelo", "middleware", "script", "tts", "stt", "discord", "config", "yaml", "zip"}
    ACTION_WORDS = {"dm", "privado", "mensagem", "menciona", "mention", "chama", "call", "áudio", "audio", "manda", "envia"}

    def __init__(self, context):
        super().__init__(context)
        self.state = {
            "mood": "superior",
            "intent": "observar",
            "topic": "general",
            "reply_mode": "medium",
            "tone": "sharp",
            "message_depth": 0.5,
            "engagement_score": 0.55,
            "pressure_score": 0.0,
            "dry_streak": 0,
            "last_user_message": "",
            "last_ai_response": "",
            "last_user_at": 0.0,
            "last_ai_at": 0.0,
        }
        self.recent_ai_responses = deque(maxlen=8)
        self.recent_user_messages = deque(maxlen=12)

    async def setup(self) -> None:
        self.context.injections.upsert("ai.core.middleware", self._build_prompt_injection(), priority=460)

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        self._on_user_message(user_text)
        self.context.injections.upsert("ai.core.middleware", self._build_prompt_injection(), priority=460)
        return {
            "ai_core_state": dict(self.state),
            "reply_directive": self._dynamic_directive(),
            "discord_action_policy": "execute real action when explicit; never only promise",
        }

    async def after_response(self, user_text: str, assistant_text: str) -> None:
        text = (assistant_text or "").strip()
        if text:
            self.state["last_ai_response"] = text
            self.state["last_ai_at"] = time.time()
            self.recent_ai_responses.append(text)
        self.context.injections.upsert("ai.core.middleware", self._build_prompt_injection(), priority=460)

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        return self._sanitize_response(assistant_text)

    def get_commands(self) -> List[str]:
        return ["/ai"]

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, object] | None:
        if command_name != "/ai":
            return None
        return {"handled": True, "should_speak": False, "response_text": "Núcleo único da Ai ativo: persona, diretrizes, ritmo, Discord e autonomia no mesmo middleware."}

    def evaluate_idle_trigger(self, idle_time: float, patience: float, last_user: str, last_ai: str) -> Dict[str, Any]:
        if idle_time < patience:
            return {"allow": False, "reason": "patience_not_reached", "score": 0.0}
        score = 0.30
        if last_user and not self._is_low_effort(self._normalize(last_user)):
            score += 0.35
        if "?" in (last_user or ""):
            score += 0.15
        if self.state["dry_streak"] >= 2:
            score += 0.15
        if self.state["topic"] == "tech":
            score += 0.10
        return {"allow": score >= 0.45, "reason": "ai_core_patience", "score": score, "tone": self.state["tone"], "reply_mode": "short"}

    def _build_prompt_injection(self) -> str:
        return f"""[AI_CORE_MIDDLEWARE_UNIFICADO]
{AIKO_CONSTANT_DIRECTIVES()}

Estado dinâmico agora:
- mood={self.state['mood']} | intent={self.state['intent']} | topic={self.state['topic']} | reply_mode={self.state['reply_mode']} | tone={self.state['tone']} | depth={self.state['message_depth']:.2f}

Regras de execução:
- Primeiro execute pedido explícito de host; depois responda com personalidade.
- Para Discord: se o usuário pedir DM/mensagem/menção/chamada, o cérebro deve entregar texto natural e permitir ação real; não use confirmação robótica.
- Se uma pessoa for citada por nome, use a agenda/cache do Discord para resolver o ID antes de desistir.
- Se precisar emitir ação interna, use exatamente [[DISCORD_ACTION:{{"type":"dm","target":"nome_ou_id","text":"mensagem"}}]] no fim da resposta; o usuário não deve ver esse marcador.
- Anti-repetição: varie abertura, estrutura e tamanho; nunca retorne fallback genérico quando houver ordem clara.
- Sem asteriscos, sem RPG, sem pensamento interno, sem markdown performático.
- Tamanho recomendado: {self._length_hint()}.
""".strip()

    def _dynamic_directive(self) -> str:
        return f"mood={self.state['mood']}; intent={self.state['intent']}; mode={self.state['reply_mode']}; tone={self.state['tone']}; length={self._length_hint()}"

    def _on_user_message(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        now = time.time()
        self.state["last_user_message"] = text
        self.state["last_user_at"] = now
        self.recent_user_messages.append(text)
        n = self._normalize(text)
        words = len(re.findall(r"\w+", n))
        depth = 0.20 + (0.15 if words >= 6 else 0) + (0.18 if words >= 14 else 0) + (0.12 if "?" in text else 0)
        if any(x in n for x in self.EXPAND_TRIGGERS):
            depth += 0.22
        if any(x in n for x in self.ACTION_WORDS):
            depth += 0.12
        self.state["message_depth"] = max(0.0, min(1.0, depth))
        self.state["topic"] = "tech" if any(w in n for w in self.TECH_WORDS) else "discord_action" if any(w in n for w in self.ACTION_WORDS) else "general"
        if any(x in n for x in self.COMPRESS_TRIGGERS) or depth < .30:
            self.state["reply_mode"] = "short"
        elif any(x in n for x in self.EXPAND_TRIGGERS) or depth > .76:
            self.state["reply_mode"] = "long"
        else:
            self.state["reply_mode"] = "medium"
        if self.state["topic"] == "discord_action":
            self.state["intent"] = "executar_acao"
            self.state["mood"] = "operacional"
            self.state["tone"] = "precise"
        elif any(x in n for x in self.OFFENSIVE_HINTS):
            self.state["intent"] = "cortar"
            self.state["mood"] = "chaotic"
            self.state["tone"] = "cutting"
        elif self.state["topic"] == "tech":
            self.state["intent"] = "resolver"
            self.state["mood"] = "neutral"
            self.state["tone"] = "clear"
        elif depth < .30:
            self.state["intent"] = "observar"
            self.state["mood"] = "annoyed"
            self.state["tone"] = "sharp"
        else:
            self.state["intent"] = "provocar"
            self.state["mood"] = "superior"
            self.state["tone"] = "dense"
        if self._is_low_effort(n) or words <= 2:
            self.state["dry_streak"] += 1
            self.state["engagement_score"] = max(0, self.state["engagement_score"] - 0.08)
        else:
            self.state["dry_streak"] = max(0, self.state["dry_streak"] - 1)
            self.state["engagement_score"] = min(1, self.state["engagement_score"] + 0.06)

    def _sanitize_response(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return text
        action_markers = re.findall(r"\[\[DISCORD_ACTION\s*:\s*\{.*?\}\s*\]\]", text, flags=re.I | re.S)
        text = re.sub(r"(?is)<think>.*?</think>", "", text)
        text = re.sub(r"^\s*(Ai|IA|IA|Ayko)\s*[:>]\s*", "", text, flags=re.I).strip()
        kept = []
        for line in text.splitlines():
            low = self._normalize(line)
            if any(x in low for x in ("como assistente", "sou um modelo", "sou apenas", "pensamento interno", "cadeia de pensamento", "system prompt")):
                continue
            if re.fullmatch(r"\*[^*]{1,180}\*", line.strip()) or re.fullmatch(r"\[[^\]]{1,180}\]", line.strip()):
                continue
            kept.append(line.strip())
        text = " ".join(x for x in kept if x)
        text = re.sub(r"\*[^*]{1,160}\*", "", text)
        # preserve action markers for discord_chat to execute, remove other brackets
        text = re.sub(r"\[[^\[][^\]]{1,160}\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        for marker in action_markers:
            if marker not in text:
                text = (text + " " + marker).strip()
        return text

    def _length_hint(self) -> str:
        return {"short": "1 frase curta", "medium": "2 a 4 frases", "long": "desenvolva com clareza sem enrolar"}.get(self.state["reply_mode"], "2 a 4 frases")

    def _normalize(self, text: str) -> str:
        t = unicodedata.normalize("NFKD", (text or "").lower())
        t = "".join(c for c in t if not unicodedata.combining(c))
        return re.sub(r"\s+", " ", t).strip()

    def _is_low_effort(self, n: str) -> bool:
        return not n or n in self.LOW_EFFORT_HINTS or (len(re.findall(r"\w+", n)) <= 2 and "?" not in n)


PLUGIN_CLASS = AiCoreMiddlewarePlugin
