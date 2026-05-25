from __future__ import annotations

"""
EmotionPersistence — salva e carrega o emotion_profile entre sessões.

Funciona como um simples JSON no disco. A cada turno o MoodPlugin
atualiza o perfil em memória; este módulo persiste periodicamente
e carrega na inicialização, fazendo a Ai "lembrar" do estado emocional
da última sessão — igual ao efeito de fine-tuning acumulativo da Neuro-sama.
"""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any


_DEFAULT_PROFILE: dict[str, Any] = {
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
    # campos adicionados pela persistência
    "_sessions": 0,
    "_total_turns": 0,
    "_first_seen": 0.0,
    "_last_saved": 0.0,
}


class EmotionPersistence:
    """Persiste emotion_profile e recent_facts em JSON para sobreviver reinicializações."""

    def __init__(self, config, state) -> None:
        self.config = config
        self.state = state
        self.log = logging.getLogger("emotion_persistence")
        cache_dir = Path(state.paths.get("cache", "data/cache"))
        self.profile_path = cache_dir / "emotion_profile.json"
        self.facts_path = cache_dir / "recent_facts.json"
        self._save_interval = float(config.get("emotion_persistence.save_interval_seconds", 30.0))
        self._task: asyncio.Task | None = None

    # ── inicialização ──────────────────────────────────────────────────────

    def load(self) -> None:
        """Carrega perfil salvo, mesclando com os defaults para não perder novos campos."""
        profile = dict(_DEFAULT_PROFILE)
        if self.profile_path.exists():
            try:
                saved = json.loads(self.profile_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    # Aceita só campos conhecidos + campos de sessão _*
                    for k, v in saved.items():
                        profile[k] = v
                    profile["_sessions"] = int(profile.get("_sessions", 0)) + 1
                    self.log.info(
                        "Perfil emocional carregado: attachment=%.2f trust=%.2f sessões=%d",
                        profile.get("attachment", 0),
                        profile.get("trust", 0),
                        profile.get("_sessions", 1),
                    )
            except Exception as exc:
                self.log.warning("Falha ao carregar perfil emocional: %s. Usando padrão.", exc)

        if not profile.get("_first_seen"):
            profile["_first_seen"] = time.time()

        self.state.emotion_profile = profile
        self.state.mood = "neutral"

        # Carrega fatos recentes persistidos
        if self.facts_path.exists():
            try:
                facts = json.loads(self.facts_path.read_text(encoding="utf-8"))
                if isinstance(facts, list):
                    self.state.recent_facts = facts[-20:]
                    self.log.info("Carregados %d fatos recentes do disco.", len(self.state.recent_facts))
            except Exception as exc:
                self.log.warning("Falha ao carregar fatos: %s", exc)

    # ── persistência periódica ─────────────────────────────────────────────

    async def start(self) -> None:
        self._task = asyncio.create_task(self._save_loop(), name="emotion_persistence_loop")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._save_now()

    async def _save_loop(self) -> None:
        """Loop de persistência emocional com auto-recuperação — nunca para."""
        consecutive_errors = 0
        while True:
            try:
                await asyncio.sleep(self._save_interval)
                self._save_now()
                consecutive_errors = 0
            except asyncio.CancelledError:
                break
            except Exception as exc:
                consecutive_errors += 1
                self.log.warning("Erro no save loop emocional #%d: %s", consecutive_errors, exc)
                await asyncio.sleep(min(self._save_interval * consecutive_errors, 120.0))

    def _save_now(self) -> None:
        try:
            profile = dict(getattr(self.state, "emotion_profile", {}) or {})
            profile["_last_saved"] = time.time()
            profile["_total_turns"] = int(profile.get("_total_turns", 0)) + 1
            self.profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            self.log.debug("Falha ao salvar perfil emocional: %s", exc)

        try:
            facts = list(getattr(self.state, "recent_facts", []) or [])[-20:]
            if facts:
                self.facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            self.log.debug("Falha ao salvar fatos recentes: %s", exc)

    # ── atualização incremental de trust; attachment permanece bloqueado ────────────────────────

    def record_positive_interaction(self, delta: float = 0.01) -> None:
        """Chamado após cada resposta bem-sucedida para aumentar attachment/trust gradualmente."""
        profile = getattr(self.state, "emotion_profile", {}) or {}
        profile["attachment"] = 0.0
        profile["trust"] = min(1.0, float(profile.get("trust", 0.62)) + delta * 0.5)
        self.state.emotion_profile = profile

    def record_negative_interaction(self, delta: float = 0.02) -> None:
        """Chamado quando o usuário demonstra insatisfação."""
        profile = getattr(self.state, "emotion_profile", {}) or {}
        profile["trust"] = max(0.0, float(profile.get("trust", 0.62)) - delta)
        self.state.emotion_profile = profile
