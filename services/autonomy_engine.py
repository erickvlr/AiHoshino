from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from app.state import TurnContext


class SafetyGovernor:
    """Governador de segurança para ações autônomas.

    A ideia é permitir presença estilo Neuro-sama sem deixar a IA executar ações
    sensíveis sem aprovação humana.
    """

    LOW_RISK = {"speak", "think", "observe", "remember"}
    MEDIUM_RISK = {"discord_channel_reply", "twitch_reply"}
    HIGH_RISK = {"discord_dm", "external_action", "file_write", "system_action"}

    def __init__(self, config, state) -> None:
        self.config = config
        self.state = state
        self.log_path = Path(str(config.get("autonomy.log_path", "data/logs/autonomy_actions.jsonl")))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def classify(self, action: dict[str, Any]) -> str:
        kind = str(action.get("action_type") or action.get("type") or "think").lower().strip()
        if kind in self.HIGH_RISK or "dm" in kind:
            return "high"
        if kind in self.MEDIUM_RISK or "reply" in kind:
            return "medium"
        return "low"

    def requires_approval(self, action: dict[str, Any]) -> bool:
        risk = self.classify(action)
        if risk == "high":
            return True
        if risk == "medium":
            return bool(self.config.get("autonomy.require_approval_for_medium_risk", False))
        return False

    def allowed_now(self, action: dict[str, Any]) -> tuple[bool, str]:
        if not bool(self.config.get("autonomy.enabled", True)) or not bool(getattr(self.state, "autonomy_enabled", True)):
            return False, "autonomia desligada"
        kind = str(action.get("action_type") or action.get("type") or "").lower()
        now = time.time()

        # Limite global por hora.
        bucket = list(getattr(self.state, "autonomy_action_timestamps", []) or [])
        bucket = [t for t in bucket if now - float(t) < 3600]
        max_hour = int(self.config.get("autonomy.max_actions_per_hour", 18))
        if len(bucket) >= max_hour:
            self.state.autonomy_action_timestamps = bucket
            return False, "limite de ações por hora atingido"

        if kind == "discord_dm":
            if not bool(self.config.get("autonomy.discord_dm_requires_owner_approval", True)):
                return False, "DM autônoma direta desabilitada por segurança"
            # DMs só podem virar proposta, nunca envio direto.
            return True, "permitido somente como proposta pendente"

        if kind in {"speak", "discord_channel_reply", "twitch_reply"}:
            last = float(getattr(self.state, "autonomy_last_external_message_at", 0.0) or 0.0)
            gap = float(self.config.get("autonomy.external_message_cooldown_seconds", 30.0))
            if last and now - last < gap:
                return False, "cooldown de mensagem externa"

        return True, "ok"

    def record(self, action: dict[str, Any], status: str, reason: str = "") -> None:
        now = time.time()
        bucket = list(getattr(self.state, "autonomy_action_timestamps", []) or [])
        bucket.append(now)
        self.state.autonomy_action_timestamps = [t for t in bucket if now - float(t) < 3600]
        if str(action.get("action_type") or action.get("type") or "") in {"speak", "discord_channel_reply", "twitch_reply", "discord_dm"}:
            self.state.autonomy_last_external_message_at = now
        row = {"time": now, "status": status, "reason": reason, "action": action}
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass


class AutonomyEngine:
    """Loop de autonomia do projeto inteiro.

    Ele não substitui o orquestrador. Ele observa estado, visão, conversa e Discord,
    decide ações pequenas e passa tudo pelo SafetyGovernor.
    """

    def __init__(self, config, state, event_bus, services: dict[str, Any] | None = None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.services = services or {}
        self.guard = SafetyGovernor(config, state)
        self.log = logging.getLogger("autonomy_engine")
        self._task: asyncio.Task | None = None
        self._running = False
        self._last_discord_proposal_at: dict[str, float] = {}

    async def start(self) -> None:
        if not bool(self.config.get("autonomy.enabled", True)):
            return
        if self._task and not self._task.done():
            return
        self._running = True
        setattr(self.state, "autonomy_enabled", True)
        self._task = asyncio.create_task(self._loop(), name="autonomy_engine")
        self.log.info("AutonomyEngine iniciado.")

    async def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

    async def _loop(self) -> None:
        await asyncio.sleep(float(self.config.get("autonomy.startup_delay_seconds", 8.0)))
        interval = max(2.0, float(self.config.get("autonomy.loop_interval_seconds", 12.0)))
        while self._running and bool(getattr(self.state, "running", True)):
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.log.debug("tick de autonomia falhou: %s", exc)
            await asyncio.sleep(interval)

    async def tick(self) -> None:
        if not bool(getattr(self.state, "autonomy_enabled", True)):
            return
        if bool(getattr(self.state, "ai_thinking", False)) or bool(getattr(self.state, "ai_speaking", False)):
            return

        score = self._autonomy_social_score()
        setattr(self.state, "autonomy_social_score", score)

        # Presença geral: só inicia fala quando vínculo/frequência/histórico justificam.
        if bool(self.config.get("autonomy.allow_proactive_speech", True)):
            min_score = float(self.config.get("autonomy.min_social_score_for_proactive_speech", 0.48))
            if score >= min_score:
                orch = self.services.get("orchestrator")
                if orch is not None and hasattr(orch, "trigger_proactive_thought"):
                    await orch.trigger_proactive_thought()

        if bool(self.config.get("autonomy.discord_social_proposals", True)):
            await self._maybe_propose_discord_dm(global_score=score)

    def _autonomy_social_score(self) -> float:
        """Score barato antes de qualquer LLM: vínculo + frequência + histórico + contexto.

        Mantém a autonomia parecida com o patience: viva e contextual, mas sem puxar
        assunto/ação quando ainda não existe relação suficiente.
        """
        now = time.time()
        turns = list(getattr(self.state, "recent_turns", []) or [])[-24:]
        discord_turns = list(getattr(self.state, "recent_discord_messages", []) or [])[-32:]
        bonds = getattr(self.state, "social_bonds", {}) or {}
        bond_values = []
        if isinstance(bonds, dict):
            for item in bonds.values():
                if isinstance(item, dict):
                    for key in ("bond", "score", "affinity", "trust", "frequency"):
                        try:
                            bond_values.append(float(item.get(key)))
                            break
                        except Exception:
                            continue
                else:
                    try:
                        bond_values.append(float(item))
                    except Exception:
                        pass
        bond = max(bond_values) if bond_values else float(getattr(self.state, "social_engagement", 0.45) or 0.45)
        bond = max(0.0, min(1.0, bond))

        recent_count = len(turns) + len(discord_turns)
        frequency = max(0.0, min(1.0, recent_count / 18.0))
        positive_words = ("kk", "haha", "obrig", "valeu", "boa", "gostei", "ajuda", "perfeito", "funcionou")
        negative_words = ("para", "cala", "chato", "spam", "não fala", "nao fala", "irritante")
        joined = " ".join(str(t.get("text", t.get("user_text", ""))) for t in (turns + discord_turns)).lower()
        positive = sum(1 for w in positive_words if w in joined)
        negative = sum(1 for w in negative_words if w in joined)
        history = max(0.0, min(1.0, 0.45 + positive * 0.08 - negative * 0.18))

        last_user = float(getattr(self.state, "last_user_activity_at", 0.0) or 0.0)
        last_ai = float(getattr(self.state, "last_ai_activity_at", 0.0) or 0.0)
        idle = max(0.0, now - max(last_user, last_ai)) if max(last_user, last_ai) else 999.0
        patience = float(getattr(self.state, "patience_level", 0.0) or 0.0)
        has_visual = bool(getattr(self.state, "last_visual_context", ""))
        familiarity = max(0.0, min(1.0, (0.35 if has_visual else 0.0) + min(idle / 180.0, 0.35) + patience * 0.30))

        score = (bond * 0.40) + (frequency * 0.25) + (history * 0.20) + (familiarity * 0.15)
        return round(max(0.0, min(1.0, score)), 3)

    async def _maybe_propose_discord_dm(self, global_score: float = 0.0) -> None:
        discord = self.services.get("discord_chat")
        llm = self.services.get("llm_text")
        if discord is None or not hasattr(discord, "propose_dm_approval"):
            return
        if llm is None:
            return

        discord_turns = list(getattr(self.state, "recent_discord_messages", []) or [])[-12:]
        if not discord_turns:
            return
        last = discord_turns[-1]
        user_id = str(last.get("user_id") or "").strip()
        if not user_id:
            return
        now = time.time()
        cooldown = float(self.config.get("autonomy.discord_dm_proposal_cooldown_seconds", 900.0))
        if now - float(self._last_discord_proposal_at.get(user_id, 0.0)) < cooldown:
            return

        # Heurística antes de LLM: só propõe se houver vínculo/frequência/histórico + sinal social real.
        text = str(last.get("text") or last.get("user_text") or "")[:500]
        low = text.lower()
        signals = ("minha ia", "meu bot", "projeto", "preciso de ajuda", "não consegui", "nao consegui", "duvida", "dúvida", "me chama", "me ajuda", "depois eu vejo")
        if not any(s in low for s in signals):
            return
        min_score = float(self.config.get("autonomy.min_social_score_for_dm_proposal", 0.62))
        if float(global_score or 0.0) < min_score:
            return

        context = {
            "last_discord_turn": last,
            "recent_discord_turns": discord_turns[-5:],
            "social_score": round(float(global_score or 0.0), 3),
            "rule": "Nunca envie DM sem permissão explícita do dono. Gere apenas proposta se for útil, gentil e contextual.",
        }
        prompt = (
            "Você é o módulo social autônomo da Ai. Decida se vale propor uma DM privada para ajudar/acompanhar um usuário.\n"
            "Responda SOMENTE JSON válido: "
            '{"propose":true|false,"target_user_id":"...","message":"texto curto da DM","reason":"motivo"}.\n'
            "Regras: não seja invasiva; não mande propaganda; não pressione; só proponha se houver contexto claro.\n"
            f"CONTEXTO:\n{json.dumps(context, ensure_ascii=False, default=str)[:3500]}"
        )
        try:
            result = await llm.generate(prompt, route="autonomy_social_controller", extra_context={"respond_json_only": True}, max_tokens=180, temperature=0.15)
            data = self._extract_json(str((result or {}).get("text") or ""))
        except Exception as exc:
            self.log.debug("LLM social proposal falhou: %s", exc)
            return
        if not isinstance(data, dict) or not data.get("propose"):
            return
        message = str(data.get("message") or "").strip()[:900]
        target = str(data.get("target_user_id") or user_id).strip()
        reason = str(data.get("reason") or "proposta social autônoma").strip()[:300]
        if not message or not target:
            return
        action = {"action_type": "discord_dm", "target_user_id": target, "message": message, "reason": reason}
        ok, why = self.guard.allowed_now(action)
        if not ok:
            self.guard.record(action, "blocked", why)
            return
        proof = await discord.propose_dm_approval(target_user_id=target, text=message, reason=reason, source="autonomy_engine")
        self._last_discord_proposal_at[target] = now
        self.guard.record(action, "pending_approval", proof or why)

    def _extract_json(self, text: str) -> Any:
        raw = str(text or "").strip()
        try:
            return json.loads(raw)
        except Exception:
            pass
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except Exception:
                return None
        return None
