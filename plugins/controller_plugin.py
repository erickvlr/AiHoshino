from __future__ import annotations

from typing import Any, Dict, List

from constants import HOST_NAME
from plugins.base import BasePlugin


class ControllerPlugin(BasePlugin):
    name = "controller_plugin"

    async def setup(self) -> None:
        # Nao injeta controller.mode em toda mensagem: isso gastava tokens ate em "oi".
        # A regra agora e acionada sob demanda pelo LLMText._apply_injection_policy
        # quando host pedir app/cmd/arquivo/url/controle local.
        self.context.injections.remove("controller.mode")

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        state = self.context.state
        return {
            "enabled": bool(getattr(state, "controller_enabled", True)),
            "permissions": getattr(state, "controller_permissions", {}),
            "host": HOST_NAME,
            "autonomy_mode": getattr(state, "autonomy_mode", "balanced"),
            "memory_mode": getattr(state, "memory_mode", "expanded"),
            "twitch_mode": getattr(state, "twitch_mode", "off"),
        }

    def get_commands(self) -> List[str]:
        return ["/controller", "/browser", "/url", "/app", "/google", "/type", "/key", "/hotkey", "/erase", "/remembermode", "/autonomy"]

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, Any] | None:
        services = self.context.services or {}
        controller = services.get("controller")
        memory = services.get("memory")
        state = self.context.state

        if command_name == "/controller":
            text = (
                "Controller status:\n"
                f"- enabled: {getattr(state, 'controller_enabled', True)}\n"
                f"- permissions: {getattr(state, 'controller_permissions', {})}\n"
                f"- autonomy_mode: {getattr(state, 'autonomy_mode', 'balanced')}\n"
                f"- memory_mode: {getattr(state, 'memory_mode', 'expanded')}\n"
                f"- twitch_mode: {getattr(state, 'twitch_mode', 'off')}"
            )
            return {"handled": True, "should_speak": False, "response_text": text}

        if command_name == "/browser":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            url = " ".join(args).strip() or None
            result = await controller.open_browser(url)
            return {"handled": True, "should_speak": True, "response_text": f"Abri o navegador para {result['target']}."}

        if command_name == "/url":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            url = " ".join(args).strip()
            if not url:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /url https://site.com"}
            result = await controller.open_url(url)
            return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}

        if command_name == "/app":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            app_name = " ".join(args).strip()
            if not app_name:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /app chrome"}
            result = await controller.open_application(app_name)
            return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}

        if command_name == "/google":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            query = " ".join(args).strip()
            if not query:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /google assunto para pesquisar"}
            result = await controller.search_google(query)
            return {"handled": True, "should_speak": True, "response_text": f"Pesquisei no Google: {result['query']}."}


        if command_name == "/type":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            text = " ".join(args)
            if not text:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /type texto para digitar"}
            result = await controller.type_text(text)
            return {"handled": True, "should_speak": True, "response_text": f"Digitei {result.get('chars', 0)} caracteres."}

        if command_name == "/key":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            key = args[0] if args else ""
            if not key:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /key enter"}
            result = await controller.press_key(key)
            return {"handled": True, "should_speak": True, "response_text": f"Pressionei {result.get('key')}."}

        if command_name == "/hotkey":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            keys = [x.strip() for x in " ".join(args).replace("+", " ").split() if x.strip()]
            if not keys:
                return {"handled": True, "should_speak": False, "response_text": "Use assim: /hotkey ctrl s"}
            result = await controller.hotkey(*keys)
            return {"handled": True, "should_speak": True, "response_text": f"Atalho executado: {'+'.join(result.get('keys', keys))}."}

        if command_name == "/erase":
            if controller is None:
                return {"handled": True, "should_speak": False, "response_text": "Controller indisponivel."}
            amount = int(args[0]) if args and args[0].isdigit() else 1
            result = await controller.erase_text(amount)
            return {"handled": True, "should_speak": True, "response_text": f"Apaguei {result.get('chars', 0)} caractere(s)."}

        if command_name == "/remembermode":
            new_mode = (args[0].strip().lower() if args else "expanded")
            state.memory_mode = new_mode
            if memory is not None:
                await memory.store_fact(f"memory_mode atual: {new_mode}", namespace="runtime_mode")
            return {"handled": True, "should_speak": False, "response_text": f"Memory mode ajustado para {new_mode}."}

        if command_name == "/autonomy":
            new_mode = (args[0].strip().lower() if args else "balanced")
            state.autonomy_mode = new_mode
            if memory is not None:
                await memory.store_fact(f"autonomy_mode atual: {new_mode}", namespace="runtime_mode")
            return {"handled": True, "should_speak": False, "response_text": f"Autonomy mode ajustado para {new_mode}."}

        return None


PLUGIN_CLASS = ControllerPlugin
