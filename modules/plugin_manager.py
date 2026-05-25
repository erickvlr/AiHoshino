from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any, Dict, List

from constants import EVENT_COMMAND_HANDLED, EVENT_PLUGIN_CALLED
from modules.base import BaseModule
from plugins.base import BasePlugin, PluginContext


class PluginManager(BaseModule):
    def __init__(self, config, state, injections, event_bus, services: Dict[str, Any] | None = None) -> None:
        super().__init__(name='plugin_manager', enabled=True)
        self.config = config
        self.state = state
        self.injections = injections
        self.event_bus = event_bus
        self.services = services or {}
        self.plugins: Dict[str, BasePlugin] = {}
        self.command_index: Dict[str, BasePlugin] = {}
        self.log = logging.getLogger('plugin_manager')

    async def load_plugins(self) -> None:
        if not self.config.get('plugins.auto_discovery', True):
            return
        plugin_dir = Path(self.state.paths['plugins'])
        allowed = set(self.config.get('plugins.enabled', []))
        blocked = set(self.config.get('plugins.blocked', []))
        for file in plugin_dir.glob('*_plugin.py'):
            if file.stem in blocked:
                continue
            if allowed and file.stem not in allowed:
                continue
            plugin = self._load_plugin(file)
            if plugin is None:
                continue
            self.plugins[plugin.name] = plugin
            for command_name in plugin.get_commands():
                self.command_index[command_name.lower()] = plugin
            await plugin.setup()
            self.log.info('Plugin carregado: %s', plugin.name)

    def _load_plugin(self, path: Path) -> BasePlugin | None:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, 'PLUGIN_CLASS'):
            return None
        plugin_class = getattr(module, 'PLUGIN_CLASS')
        return plugin_class(PluginContext(config=self.config, state=self.state, injections=self.injections, services=self.services))

    async def build_runtime_context(self, user_text: str) -> Dict[str, Any]:
        context: Dict[str, Any] = {}
        for plugin in self.plugins.values():
            try:
                data = await plugin.provide_context(user_text)
            except Exception as exc:
                self.log.warning('Plugin %s falhou ao gerar contexto: %s', plugin.name, exc)
                continue
            if data:
                context[plugin.name] = data
        return context

    async def maybe_handle_command(self, user_text: str) -> Dict[str, Any] | None:
        if not self.config.get('orchestrator.allow_command_plugins', True):
            return None
        text = (user_text or '').strip()
        if not text.startswith('/'):
            return None
        parts = text.split()
        command_name = parts[0].lower()
        args = parts[1:]
        plugin = self.command_index.get(command_name)
        if plugin is None:
            return {'handled': True, 'should_speak': True, 'response_text': f'Comando não reconhecido: {command_name}'}
        result = await plugin.handle_command(command_name, args, text)
        if result is None:
            return None
        await self.event_bus.publish(EVENT_COMMAND_HANDLED, {'command': command_name, 'plugin': plugin.name, 'result': result})
        return result

    async def before_response(self, user_text: str) -> None:
        for plugin in self.plugins.values():
            await plugin.before_response(user_text)
            await self.event_bus.publish(EVENT_PLUGIN_CALLED, {'plugin': plugin.name, 'hook': 'before_response'})

    async def after_response(self, user_text: str, assistant_text: str) -> None:
        for plugin in self.plugins.values():
            await plugin.after_response(user_text, assistant_text)
            await self.event_bus.publish(EVENT_PLUGIN_CALLED, {'plugin': plugin.name, 'hook': 'after_response'})

    async def filter_response(self, user_text: str, assistant_text: str) -> str:
        filtered = assistant_text
        for plugin in self.plugins.values():
            try:
                filtered = await plugin.filter_response(user_text, filtered)
            except Exception as exc:
                self.log.warning('Plugin %s falhou ao filtrar resposta: %s', plugin.name, exc)
                continue
            await self.event_bus.publish(EVENT_PLUGIN_CALLED, {'plugin': plugin.name, 'hook': 'filter_response'})
        return filtered

    def list_commands(self) -> List[str]:
        return sorted(self.command_index.keys())
