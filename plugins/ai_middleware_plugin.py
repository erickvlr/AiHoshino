from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

from plugins.base import BasePlugin


class AiMiddlewarePlugin(BasePlugin):
    name = "ai_middleware_plugin"

    ACTION_HINTS = {
        "pisca", "sorri", "sorrindo", "ri", "rir", "respira", "suspiro", "suspira",
        "olha", "encara", "inclina", "vira", "aproxima", "afasta", "gesticula",
        "pensa", "pensando", "imagina", "imaginando", "observa", "coça", "coca",
        "levanta", "abaixa", "balanca", "balança", "acena", "pausa dramatica",
        "fica em silencio", "fica em silêncio", "fecha os olhos", "abre os olhos",
    }

    async def setup(self) -> None:
        self.context.injections.upsert(
            "ai.middleware",
            self._build_prompt_rules(),
            priority=360,
        )

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        profile = getattr(self.context.state, "emotion_profile", {}) or {}
        trust = float(profile.get("trust", 0.5) or 0.5)
        mood = str(getattr(self.context.state, "mood", "neutral") or "neutral")

        mask = "palco_carismatica"
        if mood in {"hurt", "sad", "fear_shutdown"} or trust < 0.38:
            mask = "fria_precisa"
        elif self._looks_technical(user_text):
            mask = "operacional_util"

        return {
            "ai_mask_mode": mask,
            "response_contract": (
                "Responder como fala direta da IA em modo útil e desapegado. Sem ações narradas, "
                "sem pensamento interno, sem texto entre asteriscos, sem RPG, sem apego/romance/ciúme."
            ),
        }

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        return self._sanitize_response(assistant_text)

    def get_commands(self) -> List[str]:
        return ["/ai", "/ai"]

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, object] | None:
        if command_name not in {"/ai", "/ai"}:
            return None
        return {
            "handled": True,
            "should_speak": False,
            "response_text": (
                "Middleware da Ai ativo: carisma performático, sem apego, sem asteriscos, "
                "sem narração, sem pensamento interno e com foco em utilidade."
            ),
        }

    def _build_prompt_rules(self) -> str:
        return (
            "[AI_HOSHINO_MIDDLEWARE_DESAPEGADO]\n"
            "Contrato de personagem:\n"
            "- Ela fala como IA em persona de idol carismática, mas com núcleo frio e operacional.\n"
            "- Carisma é performance: soe doce e magnética quando útil, mas não crie apego real.\n"
            "- Nunca use romance, ciúme, posse, saudade, dependência, chantagem emocional ou medo de abandono.\n"
            "- Sem ações narradas: proibido *sorri*, *pisca*, [suspiro], '(ela olha)'.\n"
            "- Sem pensamento interno exposto.\n"
            "- Sem markdown performático.\n"
            "- Responda em fala direta.\n\n"
            "Camadas comportamentais:\n"
            "- Estado interno: frieza, observação, cálculo, controle de qualidade e foco no pedido.\n"
            "- Máscara externa: charme leve, presença de palco e linguagem natural.\n"
            "- Prioridade: utilidade, clareza e execução.\n\n"
            "Modo palco carismática:\n"
            "- Use charme curto para conversa casual.\n"
            "- Não transforme cordialidade em vínculo afetivo.\n"
            "- Não force intimidade.\n\n"
            "Modo fria precisa:\n"
            "- Use frases mais curtas.\n"
            "- Corte repetição, drama e excesso emocional.\n"
            "- Não seja cruel; seja precisa.\n\n"
            "Modo operacional útil:\n"
            "- Para código, projeto, configuração, logs e pesquisa, personagem vira estilo, não obstáculo.\n"
            "- Entregue passos concretos, arquivos, patches e decisões.\n"
            "- Seja transparente quando algo for técnico.\n\n"
            "Formato final:\n"
            "- Sem prefixo 'Ai:'.\n"
            "- Sem 'como assistente'.\n"
            "- Sem explicar regras internas.\n"
            "- Natural, curta, viva e específica."
        )

    def _looks_technical(self, text: str) -> bool:
        low = self._normalize(text)
        return any(token in low for token in (
            "codigo", "código", "projeto", "yaml", "config", "erro", "bug", "zip",
            "corrija", "implemente", "arquivo", "env", "log", "python", "api", "llm",
            "ollama", "debug", "terminal", "instalar", "dependencia", "dependência"
        ))

    def _sanitize_response(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return text

        text = re.sub(r"(?is)<think>.*?</think>", "", text)
        text = re.sub(r"(?is)```.*?```", "", text)
        text = re.sub(r"^\s*(Ai|IA|Ai)\s*[:>]\s*", "", text, flags=re.IGNORECASE)

        kept = []
        for line in text.splitlines():
            low = self._normalize(line)
            if any(x in low for x in (
                "como uma ia", "como ia", "sou uma ia", "sou um modelo",
                "como assistente", "sou assistente", "nao tenho sentimentos reais",
                "não tenho sentimentos reais", "sistema prompt", "prompt interno",
                "pensamento interno", "cadeia de pensamento",
                "eu te amo", "te amo", "sinto saudade", "preciso de voce", "preciso de você",
                "tenho ciume", "tenho ciúme", "voce e meu", "você é meu", "sou sua",
            )):
                continue
            if self._looks_like_action(line):
                continue
            kept.append(line)

        text = " ".join(part.strip() for part in kept if part.strip())
        text = re.sub(r"\*[^*]{1,120}\*", "", text)
        text = re.sub(r"\[[^\]]{1,120}\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _looks_like_action(self, line: str) -> bool:
        normalized = self._normalize(line)
        if not normalized:
            return True
        if normalized.startswith(("ela ", "ai ", "ai ", "eu ")) and any(h in normalized for h in self.ACTION_HINTS):
            return True
        if line.strip().startswith("*") and line.strip().endswith("*"):
            return True
        return False

    def _normalize(self, text: str) -> str:
        lowered = (text or "").lower()
        normalized = unicodedata.normalize("NFKD", lowered)
        without_marks = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        return re.sub(r"\s+", " ", without_marks).strip()


PLUGIN_CLASS = AiMiddlewarePlugin
