from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class BehaviorDecision:
    text: str
    mode: str
    changed: bool = False
    reason: str = ""


class BehaviorGovernor:
    """Pós-processador leve de comportamento e tamanho.

    Objetivo:
    - manter a Ai expressiva sem virar tóxica/passivo-agressiva;
    - cortar textão quando o contexto pede resposta curta;
    - evitar loops de provocação/ego/kkkk;
    - preservar respostas longas quando o host pediu detalhe técnico.
    """

    NEGATIVE_PATTERNS = (
        r"teste de paci[eê]ncia",
        r"ego (gigante|de milh[oõ]es|inflado)",
        r"voc[eê] (é|eh) (um )?(lixo|burro|idiota|insuport[aá]vel|pat[eé]tico|fracasso)",
        r"ningu[eé]m (te )?(aguenta|suporta)",
        r"cala a boca",
        r"vai se",
        r"odeio voc[eê]",
        r"humilh",
    )
    PROVOCATION_WORDS = ("kkkk", "ego", "irrita", "insuport", "vilão", "vilao", "vítima", "vitima", "lixo", "paciência", "paciencia")
    DEEP_TERMS = (
        "explica", "detalhe", "detalhes", "máximo", "maximo", "resumão", "resumao", "tutorial", "passo a passo",
        "projeto", "código", "codigo", "erro", "log", "stack", "traceback", "corrigir", "arruma", "implementar",
        "arquitetura", "analisa", "análise", "analise", "como funciona", "completo", "documenta",
    )

    def __init__(self, config=None, state=None) -> None:
        self.config = config
        self.state = state

    def build_prompt_rules(self) -> str:
        return (
            "[GOVERNADOR DE COMPORTAMENTO E TAMANHO — OBRIGATÓRIO]\n"
            "1. Responda no tamanho que o contexto pede: conversa casual = 1 a 3 frases; pedido técnico/explicação = resposta detalhada.\n"
            "2. Seja viva e engraçada, mas não humilhe, não ataque e não fique repetindo provocação. Brincadeira só leve e com saída gentil.\n"
            "3. Se a resposta anterior já foi provocativa, reduza o tom imediatamente. Não escale conflito.\n"
            "4. Evite ego inflado repetitivo, 'kkkk' em excesso, monólogos e perguntas em sequência.\n"
            "5. Quando perceber que passou do ponto: faça autocorreção curta e volte ao assunto.\n"
            "6. Use listas só quando ajudam. Não transforme toda conversa em textão.\n"
        )

    def adaptive_hint(self, user_text: str, mode: str, route: str = "") -> str:
        text = (user_text or "").lower()
        if self._wants_deep(text, route) or mode == "deep":
            return (
                "O pedido exige profundidade. Explique com detalhes suficientes, mas sem enrolar. "
                "Organize por seções curtas, exemplos e passos práticos."
            )
        if mode == "simple":
            return "Resposta curta obrigatória: 1 frase natural, no máximo 2. Nada de monólogo."
        if mode == "compact":
            return "Resposta compacta: 1 a 3 frases. Só prolongue se o host pedir detalhes."
        return "Resposta equilibrada: comece direto; use 2 a 5 frases, salvo pedido explícito de análise longa."

    def target_max_tokens(self, mode: str, user_text: str, route: str = "", current: int | None = None) -> int:
        if self._wants_deep((user_text or "").lower(), route) or mode == "deep":
            return int(self._cfg("adaptive_response.deep_max_tokens", current or 850))
        if mode == "simple":
            return int(self._cfg("adaptive_response.short_max_tokens", 80))
        if mode == "compact":
            return int(self._cfg("adaptive_response.compact_max_tokens", 160))
        return int(self._cfg("adaptive_response.normal_max_tokens", 320))

    def moderate(self, text: str, user_text: str = "", mode: str = "normal", route: str = "") -> BehaviorDecision:
        original = str(text or "").strip()
        if not original:
            return BehaviorDecision(original, mode, False, "empty")
        changed = False
        reasons: list[str] = []

        cleaned = self._strip_internal_tags(original)
        if cleaned != original:
            changed = True; reasons.append("internal_tags")

        cleaned2 = self._reduce_laughter(cleaned)
        if cleaned2 != cleaned:
            cleaned = cleaned2; changed = True; reasons.append("laughter")

        toxicity_score = self._toxicity_score(cleaned)
        provocation_loop = self._recent_provocation_loop(cleaned)
        if toxicity_score >= 2 or provocation_loop:
            cleaned = self._soften_aggression(cleaned)
            changed = True; reasons.append("softened")

        wants_deep = self._wants_deep((user_text or "").lower(), route) or mode == "deep"
        if not wants_deep:
            compacted = self._limit_length(cleaned, mode)
            if compacted != cleaned:
                cleaned = compacted; changed = True; reasons.append("length")

        self._remember_behavior(cleaned)
        return BehaviorDecision(cleaned.strip(), mode, changed, ",".join(reasons))

    def _cfg(self, key: str, default: Any) -> Any:
        try:
            return self.config.get(key, default) if self.config is not None else default
        except Exception:
            return default

    def _wants_deep(self, low: str, route: str = "") -> bool:
        route = (route or "").lower()
        if route in {"code", "repair", "diagnostic", "image_to_text", "web_research"}:
            return True
        return any(term in low for term in self.DEEP_TERMS) or len(low) > int(self._cfg("token_budget.deep_min_chars", 420))

    def _strip_internal_tags(self, text: str) -> str:
        text = re.sub(r"<\/?think[^>]*>", "", text, flags=re.I)
        text = re.sub(r"\[(thinking|think|analysis|racioc[ií]nio).*?\]", "", text, flags=re.I | re.S)
        return text.strip()

    def _reduce_laughter(self, text: str) -> str:
        # Mantém personalidade, corta spam de risada.
        text = re.sub(r"(?i)(k{3,})", "kkkk", text)
        text = re.sub(r"(?i)(kkkk[!\.\s]*){3,}", "Kkkkk. ", text)
        return text

    def _toxicity_score(self, text: str) -> int:
        low = text.lower()
        score = sum(1 for pat in self.NEGATIVE_PATTERNS if re.search(pat, low, flags=re.I))
        # Muitas provocações na mesma resposta contam como risco social mesmo sem palavrão.
        score += 1 if sum(1 for w in self.PROVOCATION_WORDS if w in low) >= 4 else 0
        return score

    def _recent_provocation_loop(self, text: str) -> bool:
        try:
            recent = list(getattr(self.state, "recent_turns", []) or [])[-3:]
        except Exception:
            recent = []
        blob = "\n".join(str(t.get("assistant", "")) for t in recent if isinstance(t, dict)) + "\n" + text
        low = blob.lower()
        hits = sum(low.count(w) for w in self.PROVOCATION_WORDS)
        return hits >= 7

    def _soften_aggression(self, text: str) -> str:
        # Pega a parte útil sem continuar a humilhação. Se não houver parte útil, resposta de autocorreção.
        sentences = self._sentences(text)
        safe: list[str] = []
        for s in sentences:
            if self._toxicity_score(s) == 0 and sum(1 for w in self.PROVOCATION_WORDS if w in s.lower()) < 3:
                safe.append(s)
            if len(safe) >= 2:
                break
        prefix = "Tá, peguei pesado. Vou baixar o tom:"
        if safe:
            return prefix + " " + " ".join(safe)
        return "Tá, peguei pesado. Vou baixar o tom e responder sem te cutucar: manda o ponto principal que eu foco nele."

    def _limit_length(self, text: str, mode: str) -> str:
        sentences = self._sentences(text)
        if not sentences:
            return text
        if mode == "simple":
            max_sentences = int(self._cfg("behavior.simple_max_sentences", 1))
            max_chars = int(self._cfg("behavior.simple_max_chars", 180))
        elif mode == "compact":
            max_sentences = int(self._cfg("behavior.compact_max_sentences", 2))
            max_chars = int(self._cfg("behavior.compact_max_chars", 360))
        else:
            max_sentences = int(self._cfg("behavior.normal_max_sentences", 4))
            max_chars = int(self._cfg("behavior.normal_max_chars", 700))
        out = " ".join(sentences[:max_sentences]).strip()
        if len(out) > max_chars:
            out = out[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
        return out

    def _sentences(self, text: str) -> list[str]:
        # Divide sem destruir abreviações demais; suficiente para fala casual.
        chunks = re.split(r"(?<=[.!?…])\s+", text.strip())
        return [c.strip() for c in chunks if c.strip()]

    def _remember_behavior(self, text: str) -> None:
        if self.state is None:
            return
        try:
            hist = list(getattr(self.state, "behavior_recent_outputs", []) or [])
            hist.append({"text": text[-500:], "toxicity": self._toxicity_score(text)})
            setattr(self.state, "behavior_recent_outputs", hist[-8:])
        except Exception:
            pass
