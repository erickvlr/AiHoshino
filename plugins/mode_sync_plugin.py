from __future__ import annotations

import time
from typing import Any, Dict

from plugins.base import BasePlugin


class ModeSyncPlugin(BasePlugin):
    name = "mode_sync_plugin"

    async def setup(self) -> None:
        # Mantido ativo por pedido do host: mode.sync faz parte do conjunto especial da Aiko.
        self.context.injections.upsert(
            "mode.sync",
            (
                "[MODE SYNC]\n"
                "Autonomia, memoria, controller, visao, coder, analyzer, focus e deep memory permanecem sincronizados. "
                "Use a capacidade certa somente quando a intenção pedir, mantendo respostas simples curtas."
            ),
            priority=92,
        )

    async def before_response(self, user_text: str) -> None:
        state = self.context.state
        now = time.time()
        preserve_special = bool(self.context.config.get("token_budget.preserve_special_modules", True))
        interval = float(self.context.config.get("prompt.injection_policy.mode_sync_interval_seconds", 600) or 600)
        last = float(state.plugin_shared.get("last_mode_sync_injection_at", 0) or 0)
        if preserve_special or now - last >= interval:
            self.context.injections.upsert(
                "mode.sync",
                (
                    "[MODE SYNC]\n"
                    "Autonomia, memoria, controller e visao devem permanecer sincronizados.\n"
                    "Quando houver contexto visual novo, trate isso como prioridade alta.\n"
                    "A Ai pode ser mais curiosa, mas deve continuar util e objetiva."
                ),
                priority=92,
            )
            state.plugin_shared["last_mode_sync_injection_at"] = now
        state.plugin_shared["last_mode_sync_at"] = now

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        state = self.context.state
        return {
            "autonomy_mode": getattr(state, "autonomy_mode", "balanced"),
            "memory_mode": getattr(state, "memory_mode", "expanded"),
            "twitch_mode": getattr(state, "twitch_mode", "off"),
            "visual_mode_active": getattr(state, "visual_mode_active", False),
            "last_visual_context": getattr(state, "last_visual_context", ""),
            "last_visual_source": getattr(state, "last_visual_source", ""),
        }


PLUGIN_CLASS = ModeSyncPlugin
