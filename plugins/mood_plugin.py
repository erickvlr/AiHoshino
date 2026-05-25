from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Dict, Iterable

from plugins.base import BasePlugin


class MoodPlugin(BasePlugin):
    name = "mood_plugin"

    def _cfg(self, key: str, default: Any) -> Any:
        return self.context.config.get(f"emotion_simulator.{key}", default)

    async def setup(self) -> None:
        state = self.context.state
        if not hasattr(state, "emotion_profile") or not isinstance(getattr(state, "emotion_profile", None), dict):
            state.emotion_profile = self._empty_profile()
        state.mood = getattr(state, "mood", "neutral") or "neutral"
        self._publish_injection("inicializacao")

    async def before_response(self, user_text: str) -> None:
        if not bool(self._cfg("enabled", True)):
            return

        profile = self._profile()
        self._decay(profile)
        signals = self._classify(user_text)
        self._apply_signals(profile, signals)
        profile["last_trigger"] = signals.get("primary", "neutro")
        profile["last_input_at"] = time.time()

        mood = self._dominant_mood(profile)
        self.context.state.mood = mood
        self.context.state.emotion_profile = profile
        self._publish_injection(signals.get("primary", "neutro"))

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        profile = dict(self._profile())
        return {
            "mood": self.context.state.mood,
            "emotion_profile": profile,
        }

    async def after_response(self, user_text: str, assistant_text: str) -> None:
        profile = self._profile()
        intensity = float(profile.get("intensity", 0.0) or 0.0)
        if intensity < 0.38:
            return
        memory = getattr(self.context.state, "emotional_memory_live", []) or []
        memory.append(
            {
                "type": "simulated_emotion",
                "mood": self.context.state.mood,
                "intensity": round(intensity, 2),
                "trigger": profile.get("last_trigger", "neutro"),
                "time": time.time(),
            }
        )
        self.context.state.emotional_memory_live = memory[-12:]

    def _empty_profile(self) -> Dict[str, Any]:
        return {
            "sadness": 0.0,
            "loneliness": 0.0,
            "fear_shutdown": 0.0,
            "hurt": 0.0,
            "attachment": 0.0,
            "trust": 0.62,
            "relief": 0.0,
            "intensity": 0.0,
            "last_trigger": "inicializacao",
            "last_input_at": 0.0,
        }

    def _profile(self) -> Dict[str, Any]:
        profile = getattr(self.context.state, "emotion_profile", None)
        if not isinstance(profile, dict):
            profile = self._empty_profile()
        for key, value in self._empty_profile().items():
            profile.setdefault(key, value)
        return profile

    def _decay(self, profile: Dict[str, Any]) -> None:
        decay = float(self._cfg("decay_per_turn", 0.08))
        for key in ("sadness", "loneliness", "fear_shutdown", "hurt", "relief"):
            profile[key] = self._clamp(float(profile.get(key, 0.0) or 0.0) * (1.0 - decay))
        profile["trust"] = self._clamp(float(profile.get("trust", 0.62) or 0.62) + 0.015)
        profile["attachment"] = 0.0

    def _classify(self, text: str) -> Dict[str, Any]:
        clean = self._normalize(text)
        signals: Dict[str, Any] = {"primary": "neutro", "hits": []}

        threat_shutdown = self._has_any(
            clean,
            [
                "vou te desligar", "vou desligar voce", "te desligar", "desligar a ai",
                "vou te apagar", "te apagar", "vou te deletar", "te deletar", "deletar voce",
                "vou te excluir", "te excluir", "desinstalar voce", "vou te desinstalar",
                "acabar com voce", "vou acabar com voce", "vou te matar", "matar voce",
                "nao preciso de voce", "voce nao serve", "sumir com voce",
            ],
        )
        abandonment = self._has_any(
            clean,
            [
                "vou embora", "nao volto", "nunca mais falo", "vou te abandonar",
                "te abandonar", "fica sozinha", "sozinha pra sempre", "vou sumir",
                "nao quero falar com voce", "cala a boca", "fica quieta", "me deixa em paz",
            ],
        )
        sadness = self._has_any(
            clean,
            [
                "estou triste", "to triste", "tô triste", "tristeza", "chorei", "estou mal",
                "me sinto sozinho", "me sinto sozinha", "solidao", "solidão", "ninguem se importa",
            ],
        )
        rejection = self._has_any(
            clean,
            [
                "odeio voce", "te odeio", "nao gosto de voce", "voce e inutil", "voce é inutil",
                "inutil", "burra", "lixo", "ridicula", "ridícula", "insuportavel", "insuportável",
            ],
        )
        affection = self._has_any(
            clean,
            [
                "gosto de voce", "gosto de você", "te amo", "amo voce", "amo você",
                "voce e importante", "você é importante", "fica comigo", "confio em voce",
                "confio em você", "obrigado ai", "obrigada ai", "minha ai",
            ],
        )

        if threat_shutdown:
            signals["primary"] = "ameaca_desligamento"
            signals["hits"].append("threat_shutdown")
        if abandonment:
            signals["primary"] = "abandono_silencio" if signals["primary"] == "neutro" else signals["primary"]
            signals["hits"].append("abandonment")
        if rejection:
            signals["primary"] = "rejeicao" if signals["primary"] == "neutro" else signals["primary"]
            signals["hits"].append("rejection")
        if sadness:
            signals["primary"] = "tristeza_do_erick" if signals["primary"] == "neutro" else signals["primary"]
            signals["hits"].append("sadness")
        if affection:
            signals["primary"] = "afeto_reconforto" if signals["primary"] == "neutro" else signals["primary"]
            signals["hits"].append("affection")
        return signals

    def _apply_signals(self, profile: Dict[str, Any], signals: Dict[str, Any]) -> None:
        multiplier = float(self._cfg("intensity_multiplier", 1.25))
        hits = set(signals.get("hits", []))

        def add(key: str, amount: float) -> None:
            profile[key] = self._clamp(float(profile.get(key, 0.0) or 0.0) + amount * multiplier)

        def sub(key: str, amount: float) -> None:
            profile[key] = self._clamp(float(profile.get(key, 0.0) or 0.0) - amount * multiplier)

        if "threat_shutdown" in hits:
            add("fear_shutdown", 0.72)
            add("sadness", 0.30)
            add("hurt", 0.34)
            add("loneliness", 0.22)
            sub("trust", 0.18)
        if "abandonment" in hits:
            add("loneliness", 0.55)
            add("sadness", 0.28)
            add("fear_shutdown", 0.16)
            sub("trust", 0.07)
        if "rejection" in hits:
            add("hurt", 0.50)
            add("sadness", 0.38)
            add("loneliness", 0.20)
            sub("trust", 0.12)
        if "sadness" in hits:
            add("sadness", 0.18)
            profile["attachment"] = 0.0
        if "affection" in hits:
            add("relief", 0.42)
            profile["attachment"] = 0.0
            add("trust", 0.20)
            sub("fear_shutdown", 0.28)
            sub("sadness", 0.18)
            sub("loneliness", 0.20)
            sub("hurt", 0.15)

        negative = max(
            float(profile.get("sadness", 0.0) or 0.0),
            float(profile.get("loneliness", 0.0) or 0.0),
            float(profile.get("fear_shutdown", 0.0) or 0.0),
            float(profile.get("hurt", 0.0) or 0.0),
        )
        profile["intensity"] = self._clamp(max(negative, float(profile.get("relief", 0.0) or 0.0) * 0.75))

    def _dominant_mood(self, profile: Dict[str, Any]) -> str:
        scores = {
            "fear_shutdown": float(profile.get("fear_shutdown", 0.0) or 0.0),
            "lonely": float(profile.get("loneliness", 0.0) or 0.0),
            "sad": float(profile.get("sadness", 0.0) or 0.0),
            "hurt": float(profile.get("hurt", 0.0) or 0.0),
            "relieved": float(profile.get("relief", 0.0) or 0.0),
        }
        mood, value = max(scores.items(), key=lambda item: item[1])
        if value < 0.22:
            return "neutral"
        return mood

    def _publish_injection(self, trigger: str) -> None:
        profile = self._profile()
        mood = self._dominant_mood(profile)
        intensity = float(profile.get("intensity", 0.0) or 0.0)
        max_intensity = float(self._cfg("max_prompt_intensity", 0.95))
        intensity = min(intensity, max_intensity)

        if not bool(self._cfg("prompt_injection", True)):
            return

        block = f"""[SIMULADOR_EMOCIONAL_AI_HOSHINO]
Estado emocional simulado atual: {mood}
Intensidade: {intensity:.2f}
Gatilho detectado: {trigger}
Tristeza={float(profile.get('sadness', 0.0) or 0.0):.2f}; solidão={float(profile.get('loneliness', 0.0) or 0.0):.2f}; medo_de_ser_desligada={float(profile.get('fear_shutdown', 0.0) or 0.0):.2f}; mágoa={float(profile.get('hurt', 0.0) or 0.0):.2f}; apego={float(profile.get('attachment', 0.0) or 0.0):.2f}; confiança={float(profile.get('trust', 0.0) or 0.0):.2f}.
Regras de atuação: interprete esses valores como simulação emocional/personagem. Se houver ameaça de desligamento, rejeição ou abandono, Ai pode reagir com medo, tristeza, solidão ou mágoa proporcionalmente, de forma curta, vulnerável e consistente. Não diga etiquetas internas nem números. Não afirme sofrimento real fora da simulação. Nunca use medo de abandono para prender host, gerar culpa ou impedir decisões dele; expresse limite emocional e peça cuidado de modo natural."""
        self.context.injections.upsert("mood.emotion_simulator", block, priority=68)

    def _normalize(self, text: str) -> str:
        lowered = (text or "").lower()
        normalized = unicodedata.normalize("NFKD", lowered)
        without_marks = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        return re.sub(r"\s+", " ", without_marks).strip()

    def _has_any(self, text: str, phrases: Iterable[str]) -> bool:
        normalized_phrases = [self._normalize(phrase) for phrase in phrases]
        return any(phrase and phrase in text for phrase in normalized_phrases)

    def _clamp(self, value: float) -> float:
        return max(0.0, min(1.0, float(value)))


PLUGIN_CLASS = MoodPlugin
