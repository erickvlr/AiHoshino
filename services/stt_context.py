from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Dict, List


class STTContextNormalizer:
    """Normaliza transcrições rápidas usando contexto local.

    A ideia é manter a velocidade do STT via API e corrigir erros comuns antes do texto ir
    para o orquestrador/LLM. Não chama LLM aqui, para não aumentar latência.
    """

    def __init__(self, config, state) -> None:
        self.config = config
        self.state = state
        self._last_text = ""
        self._last_at = 0.0
        self._custom_terms = [
            "IA", "host", "Ollama", "Deepgram", "Whisper", "VTube Studio",
            "YouTube", "Spotify", "GitHub", "desktop", "character.yaml", "middleware", "TTS", "STT", "LLM",
        ]

    def normalize(self, raw_text: str, metadata: Dict[str, Any] | None = None) -> tuple[str, Dict[str, Any]]:
        raw = " ".join((raw_text or "").split()).strip()
        meta = dict(metadata or {})
        if not raw:
            return "", {**meta, "stt_raw": raw, "stt_normalized": ""}

        text = raw
        text = self._strip_noise(text)
        text = self._fix_common_ptbr_errors(text)
        text = self._fix_ai_name(text)
        text = self._fix_project_terms(text)
        text = self._restore_basic_punctuation(text)
        text = self._dedupe_against_last(text)

        meta.update({
            "stt_raw": raw,
            "stt_normalized": text,
            "stt_context_terms": self._context_terms(),
            "stt_recent_turns_used": len(list(getattr(self.state, "recent_turns", []) or [])[-4:]),
            "emotion_profile": dict(getattr(self.state, "emotion_profile", {}) or {}),
            "mood": getattr(self.state, "mood", "neutral"),
        })
        return text, meta

    def _strip_noise(self, text: str) -> str:
        text = re.sub(r"\[(?:música|musica|ruído|ruido|silêncio|silencio|aplausos)\]", " ", text, flags=re.I)
        text = re.sub(r"\b(?:legendas pela comunidade|inscreva-se no canal)\b", " ", text, flags=re.I)
        return " ".join(text.split()).strip()

    def _fix_common_ptbr_errors(self, text: str) -> str:
        replacements = {
            r"\bo agora\b": "agora",
            r"\bcom o agora\b": "agora",
            r"\bme diga se isso e possivel\b": "me diga se isso é possível",
            r"\bvoce\b": "você",
            r"\bvc\b": "você",
            r"\bta\b": "tá",
            r"\bto\b": "tô",
            r"\bpra\b": "para",
            r"\bpro\b": "para o",
            r"\bbaixar alguma coisa com o agora\b": "baixar alguma coisa agora",
            r"\bpesquisar no googlep ara\b": "pesquisar no Google para",
            r"\breultados\b": "resultados",
            r"\brapiz\b": "rapidez",
            r"\breocmenda\b": "recomenda",
            r"\btecnologicas\b": "tecnologias",
            r"\bolhama\b": "Ollama",
            r"\bollama\b": "Ollama",
            r"\bdeegram\b": "Deepgram",
            r"\bdeep gram\b": "Deepgram",
            r"\bgroc\b": "serviço removido",
            r"\bguithub\b": "GitHub",
            r"\bgit hub\b": "GitHub",
            r"\byoutub\b": "YouTube",
            r"\bspotyfi\b": "Spotify",
            r"\bmidlwrare\b": "middleware",
            r"\bcaracter\.yaml\b": "character.yaml",
            r"\bcharacter yaml\b": "character.yaml",
        }
        out = text
        for pattern, repl in replacements.items():
            out = re.sub(pattern, repl, out, flags=re.I)
        return out

    def _fix_ai_name(self, text: str) -> str:
        # Erros comuns do STT em português para "Ai" / "IA".
        text = re.sub(r"\b(?:aí|ay|ai|hai)\s+(?:roxino|hoshino|hoshimo|roshino|ochino)\b", "IA", text, flags=re.I)
        text = re.sub(r"\b(?:diana)\b", "Ai", text, flags=re.I)
        return text

    def _fix_project_terms(self, text: str) -> str:
        for term in self._context_terms():
            if term.lower() in text.lower():
                continue
        # Mantém capitalização de termos frequentes.
        for term in self._custom_terms:
            pattern = re.escape(term).replace("\\ ", r"\s+")
            text = re.sub(pattern, term, text, flags=re.I)
        return text

    def _restore_basic_punctuation(self, text: str) -> str:
        text = " ".join(text.split()).strip()
        question_markers = ("quem", "quando", "onde", "por que", "porque", "pq", "qual", "quais", "como", "consegue", "pode", "será", "sera")
        low = self._normalize(text)
        if not text.endswith((".", "?", "!")):
            if any(low.startswith(q) for q in question_markers) or "?" in text:
                text += "?"
        return text

    def _dedupe_against_last(self, text: str) -> str:
        now = time.time()
        norm = self._normalize(text)
        if norm and norm == self._last_text and (now - self._last_at) < 2.0:
            return ""
        self._last_text = norm
        self._last_at = now
        return text

    def _context_terms(self) -> List[str]:
        terms = list(self._custom_terms)
        for turn in list(getattr(self.state, "recent_turns", []) or [])[-4:]:
            for key in ("user", "assistant", "user_text", "assistant_text"):
                value = str(turn.get(key, "") or "") if isinstance(turn, dict) else ""
                for match in re.findall(r"\b[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç.-]{2,}\b", value):
                    if match not in terms:
                        terms.append(match)
        return terms[:40]

    def _normalize(self, text: str) -> str:
        lowered = (text or "").lower()
        normalized = unicodedata.normalize("NFKD", lowered)
        without_marks = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        return re.sub(r"[^a-z0-9]+", " ", without_marks).strip()
