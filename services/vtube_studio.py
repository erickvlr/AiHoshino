from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable

import websockets

from constants import EVENT_VTS_CONNECTED, EVENT_VTS_DISCONNECTED


class VTubeStudioService:
    """Integração local com VTube Studio adaptada do módulo VTuber do Z-Waif."""

    def __init__(self, config, state, event_bus) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger('vtube_studio')
        self.websocket = None
        self.token: str | None = None
        self._lock = asyncio.Lock()
        self._last_emote_at: float = 0.0
        self._last_emote_name: str = ''
        self._hotkey_cache: list[dict[str, Any]] = []

    async def connect(self) -> bool:
        if not self.config.get('vtube_studio.enabled', False):
            return False
        url = self.config.env(
            self.config.get('vtube_studio.websocket_url_env', 'VTUBE_STUDIO_WS_URL'),
            self.config.get('vtube_studio.websocket_url', 'ws://127.0.0.1:8001'),
        )
        try:
            if self.websocket is not None:
                return True
            self.websocket = await websockets.connect(url, open_timeout=5)
            await self._authenticate()
            self.state.vtube_connected = True
            self._connect_failed_logged = False  # reset para logar de novo se desconectar
            await self.event_bus.publish(EVENT_VTS_CONNECTED, {'url': url})
            self.log.info('Conectado ao VTube Studio em %s', url)
            return True
        except Exception as exc:
            self.websocket = None
            self.state.vtube_connected = False
            # Loga WARNING só uma vez; depois vira DEBUG para não poluir o console
            if not getattr(self, '_connect_failed_logged', False):
                self.log.warning('VTube Studio indisponível (%s). Continuando sem ele.', type(exc).__name__)
                self._connect_failed_logged = True
            else:
                self.log.debug('VTube Studio ainda indisponível: %s', exc)
            return False

    async def disconnect(self) -> None:
        if self.websocket is not None:
            await self.websocket.close()
            self.websocket = None
        if self.state.vtube_connected:
            self.state.vtube_connected = False
            await self.event_bus.publish(EVENT_VTS_DISCONNECTED, {})

    async def ensure_connected(self) -> bool:
        if self.state.vtube_connected and self.websocket is not None:
            return True
        return await self.connect()

    async def _authenticate(self) -> None:
        token_path = Path(self.config.get('vtube_studio.token_path', 'data/cache/vtube_studio_token.json'))
        if not token_path.is_absolute():
            token_path = Path(self.state.paths['root']) / token_path
        token_path.parent.mkdir(parents=True, exist_ok=True)
        if token_path.exists():
            try:
                self.token = json.loads(token_path.read_text(encoding='utf-8')).get('authenticationToken')
            except Exception:
                self.token = None
        if self.token is None:
            response = await self._request('AuthenticationTokenRequest', {
                'pluginName': self.config.get('vtube_studio.plugin_name', 'IA'),
                'pluginDeveloper': self.config.get('vtube_studio.plugin_developer', 'host'),
                'pluginIcon': None,
            })
            self.token = ((response or {}).get('data') or {}).get('authenticationToken')
            if self.token:
                token_path.write_text(json.dumps({'authenticationToken': self.token}, ensure_ascii=False, indent=2), encoding='utf-8')
        if self.token:
            await self._request('AuthenticationRequest', {
                'pluginName': self.config.get('vtube_studio.plugin_name', 'IA'),
                'pluginDeveloper': self.config.get('vtube_studio.plugin_developer', 'host'),
                'authenticationToken': self.token,
            })

    async def _request(self, message_type: str, data: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if self.websocket is None:
            raise RuntimeError('VTube Studio não conectado.')
        payload = {
            'apiName': 'VTubeStudioPublicAPI',
            'apiVersion': '1.0',
            'requestID': str(uuid.uuid4())[:32],
            'messageType': message_type,
        }
        if data is not None:
            payload['data'] = data
        async with self._lock:
            await self.websocket.send(json.dumps(payload, ensure_ascii=False))
            raw = await self.websocket.recv()
        return json.loads(raw)

    async def _hotkeys(self) -> list[dict[str, Any]]:
        if self._hotkey_cache:
            return self._hotkey_cache
        if not await self.ensure_connected():
            return []
        data = await self._request('HotkeysInCurrentModelRequest')
        hotkeys = ((data or {}).get('data') or {}).get('availableHotkeys') or []
        self._hotkey_cache = list(hotkeys)
        return self._hotkey_cache

    async def trigger_hotkey(self, hotkey_name_or_id: str) -> bool:
        if not hotkey_name_or_id:
            return False
        if not await self.ensure_connected():
            return False
        try:
            hotkey_id = await self._resolve_hotkey_id(hotkey_name_or_id)
            if not hotkey_id:
                self.log.debug('Hotkey VTS não encontrada: %s', hotkey_name_or_id)
                return False
            await self._request('HotkeyTriggerRequest', {'hotkeyID': hotkey_id})
            return True
        except Exception as exc:
            self.log.warning('Falha ao disparar hotkey do VTube Studio: %s', exc)
            return False

    async def _resolve_hotkey_id(self, name_or_id: str) -> str:
        value = (name_or_id or '').strip()
        if not value:
            return ''
        hotkeys = await self._hotkeys()
        lowered = value.casefold()
        for h in hotkeys:
            if str(h.get('hotkeyID', '')).casefold() == lowered:
                return str(h.get('hotkeyID', ''))
        for h in hotkeys:
            if str(h.get('name', '')).casefold() == lowered:
                return str(h.get('hotkeyID', ''))
        return value

    async def set_parameter(self, parameter: str, value: float, weight: float = 1.0) -> bool:
        if not parameter:
            return False
        if not await self.ensure_connected():
            return False
        try:
            await self._request('InjectParameterDataRequest', {
                'parameterValues': [{'id': parameter, 'value': float(value), 'weight': float(weight)}]
            })
            return True
        except Exception as exc:
            self.log.debug('Falha ao enviar parâmetro VTS %s=%s: %s', parameter, value, exc)
            return False

    async def mouth_pulse(self, strength: float = 0.6, seconds: float = 0.45) -> None:
        parameter = self.config.get('vtube_studio.parameters.mouth_open', 'MouthOpen')
        frames = max(4, int(seconds * 30))
        for i in range(frames):
            v = max(0.0, min(1.0, math.sin((i / max(1, frames - 1)) * math.pi) * strength))
            await self.set_parameter(parameter, v)
            await asyncio.sleep(1 / 30)
        await self.set_parameter(parameter, 0.0)

    async def apply_expression_from_text(self, user_text: str = '', answer_text: str = '', mood: str = '') -> str:
        if not self.config.get('vtube_studio.enabled', False):
            return ''
        if not self.config.get('vtube_studio.zwaif_emotes.enabled', True):
            return ''
        text = ' '.join([user_text or '', answer_text or '', mood or '']).casefold()
        emote_name = self._detect_emote_name(text)
        if not emote_name:
            return ''
        now = time.time()
        cooldown = float(self.config.get('vtube_studio.zwaif_emotes.cooldown_seconds', 1.2))
        if self._last_emote_name == emote_name and now - self._last_emote_at < cooldown:
            return ''
        hotkey = self.config.get(f'vtube_studio.zwaif_emotes.map.{emote_name}', '')
        if not hotkey:
            return ''
        ok = await self.trigger_hotkey(str(hotkey))
        if ok:
            self._last_emote_name = emote_name
            self._last_emote_at = now
            self.state.active_scene = f'vtube:{emote_name}'
            return emote_name
        return ''

    def _detect_emote_name(self, text: str) -> str:
        rules = self.config.get('vtube_studio.zwaif_emotes.keywords', {}) or {}
        order = ['fear', 'sad', 'lonely', 'angry', 'happy', 'curious', 'neutral']
        for name in order:
            words = rules.get(name, []) or []
            if self._contains_any(text, words):
                return name
        return ''

    @staticmethod
    def _contains_any(text: str, keywords: Iterable[str]) -> bool:
        for kw in keywords:
            k = str(kw).strip().casefold()
            if not k:
                continue
            if k in text:
                return True
            if re.search(r'\b' + re.escape(k) + r'\b', text):
                return True
        return False

    async def look_level(self, value: float) -> str:
        try:
            v = max(-1.0, min(1.0, float(value)))
        except Exception:
            return ''
        if abs(v) < 0.2:
            name = 'center'
        elif v < -0.67:
            name = 'look_hard_left'
        elif v < -0.4:
            name = 'look_left'
        elif v < -0.2:
            name = 'look_soft_left'
        elif v > 0.67:
            name = 'look_hard_right'
        elif v > 0.4:
            name = 'look_right'
        else:
            name = 'look_soft_right'
        hotkey = self.config.get(f'vtube_studio.zwaif_look.map.{name}', '')
        if hotkey:
            await self.trigger_hotkey(str(hotkey))
        return name
