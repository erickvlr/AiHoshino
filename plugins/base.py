from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class PluginContext:
    config: Any
    state: Any
    injections: Any
    services: Dict[str, Any] | None = None


class BasePlugin:
    name = 'base_plugin'

    def __init__(self, context: PluginContext) -> None:
        self.context = context

    async def setup(self) -> None:
        return None

    async def provide_context(self, user_text: str) -> Dict[str, Any]:
        return {}

    async def before_response(self, user_text: str) -> None:
        return None

    async def after_response(self, user_text: str, assistant_text: str) -> None:
        return None

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        return assistant_text

    def get_commands(self) -> List[str]:
        return []

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, Any] | None:
        return None
