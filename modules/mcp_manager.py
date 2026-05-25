from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Dict

from modules.base import BaseModule


class MCPManager(BaseModule):
    """MCP interno e enxuto para ferramentas locais da Ai.

    Ele transforma tool calls em chamadas reais do ControllerService/LLM de visão,
    sem depender do LLM fingir que executou comandos.
    """

    def __init__(self, config, state, event_bus, services: Dict[str, Any] | None = None) -> None:
        super().__init__(name="mcp_manager", enabled=bool(config.get("mcp.enabled", True)))
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.services = services or {}
        self.log = logging.getLogger("mcp")

    def describe_tools(self) -> str:
        return (
            "[MCP TOOLS AVAILABLE]\n"
            "- system_control.open_browser(target)\n"
            "- system_control.open_url(url)\n"
            "- system_control.open_app(app)\n"
            "- web_search.open_google(query)\n"
            "- vision_capture.describe_current_screen(query)\n"
            "Formato JSON: {\"mcp_server\":\"system_control\",\"tool\":\"open_app\",\"arguments\":{\"app\":\"discord\"}}"
        )

    def parse_tool_call(self, text: str) -> dict[str, Any] | None:
        raw = (text or "").strip()
        if not raw:
            return None
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", raw):
            try:
                payload, _ = decoder.raw_decode(raw[match.start():])
            except Exception:
                continue
            if isinstance(payload, dict) and payload.get("mcp_server") and payload.get("tool"):
                payload.setdefault("arguments", {})
                if isinstance(payload["arguments"], dict):
                    return payload
        return None

    async def execute_tool_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("MCP esta desativado.")
        server = str(payload.get("mcp_server", "")).strip()
        tool = str(payload.get("tool", "")).strip()
        args = payload.get("arguments", {}) or {}
        if not isinstance(args, dict):
            args = {}

        if server == "system_control":
            return await self._system_control(tool, args)
        if server == "web_search":
            return await self._web_search(tool, args)
        if server == "media_control":
            return await self._media_control(tool, args)
        if server == "vision_capture":
            return await self._vision_capture(tool, args)
        raise RuntimeError(f"Servidor MCP desconhecido: {server}")

    async def _system_control(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        controller = self.services.get("controller")
        if controller is None:
            raise RuntimeError("Controller indisponivel no MCP.")
        if tool == "open_browser":
            return await controller.open_browser(str(args.get("target") or ""))
        if tool == "open_url":
            return await controller.open_url(str(args.get("url") or ""))
        if tool == "open_app":
            return await controller.open_application(str(args.get("app") or ""))
        raise RuntimeError(f"Ferramenta system_control desconhecida: {tool}")

    async def _web_search(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        controller = self.services.get("controller")
        if controller is None:
            raise RuntimeError("Controller indisponivel no MCP.")
        if tool in {"open_google", "search"}:
            return await controller.search_google(str(args.get("query") or ""))
        raise RuntimeError(f"Ferramenta web_search desconhecida: {tool}")


    async def _media_control(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        controller = self.services.get("controller")
        if controller is None:
            raise RuntimeError("Controller indisponivel no MCP.")
        query = str(args.get("query") or args.get("music") or args.get("target") or "")
        provider = str(args.get("provider") or "")
        if tool in {"search_youtube", "open_youtube", "youtube_search"}:
            return await controller.search_youtube(query)
        if tool in {"search_spotify", "open_spotify", "spotify_search"}:
            return await controller.search_spotify(query)
        if tool in {"play_music", "play_audio", "music"}:
            return await controller.play_music(query, provider=provider)
        raise RuntimeError(f"Ferramenta media_control desconhecida: {tool}")

    async def _vision_capture(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool not in {"describe_current_screen", "analyze_current_screen", "last_summary"}:
            raise RuntimeError(f"Ferramenta vision_capture desconhecida: {tool}")
        if tool == "last_summary":
            text = str(getattr(self.state, "last_visual_context", "") or "").strip()
            return {"ok": bool(text), "action": "vision_last_summary", "text": text}

        image_llm = self.services.get("llm_image")
        app = self.services.get("application")
        query = str(args.get("query") or "Descreva a tela atual em uma frase curta.")
        if image_llm is None:
            return {"ok": False, "action": "vision_capture", "text": "Visao indisponivel."}

        image_b64 = None
        if app is not None and hasattr(app, "_capture_screen_b64"):
            try:
                image_b64 = await app._capture_screen_b64()
            except Exception as exc:
                self.log.debug("Falha ao capturar tela pelo app: %s", exc)
        if not image_b64:
            return {"ok": False, "action": "vision_capture", "text": str(getattr(self.state, "last_visual_context", "") or "")}

        try:
            result = await image_llm.describe(
                query,
                image_urls=[image_b64],
                extra_context={
                    "source": "mcp_controller_context",
                    "recent_turns": list(getattr(self.state, "recent_turns", []) or [])[-6:],
                    "last_user_text": getattr(self.state, "last_user_text", ""),
                    "last_answer_text": getattr(self.state, "last_answer_text", ""),
                },
            )
            text = str(result.get("text") or "").strip()
            if text:
                self.state.last_visual_context = text[:1200]
                self.state.last_visual_source = "mcp_controller_context"
            return {"ok": bool(text), "action": "vision_capture", "text": text}
        except Exception as exc:
            self.log.debug("MCP vision falhou: %s", exc)
            return {"ok": False, "action": "vision_capture", "text": str(getattr(self.state, "last_visual_context", "") or "")}
