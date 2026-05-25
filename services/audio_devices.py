from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import sounddevice as sd

from constants import EVENT_AUDIO_DEVICES_REFRESHED


class AudioDeviceService:
    """Resolve dispositivos de áudio sem cair em SteelSeries/Windows padrão.

    Regra do Erick:
    - saída/TTS deve ir para cabo virtual (ex.: CABLE Input / VB-Audio Virtual Cable)
    - microfone virtual deve preferir CABLE Output quando configurado
    - fallback só pode procurar outras variações de cabo virtual
    - nunca usar SteelSeries nem saída padrão do Windows como fallback quando
      audio.discovery.virtual_only_fallback=true
    """

    BLOCKED_FALLBACK_TERMS = (
        'steelseries',
        'steel series',
        'sonar',
        'headset',
        'headphone',
        'speaker',
        'alto-falante',
        'alto falante',
        'realtek',
        'nvidia',
        'monitor',
        'default',
        'padrao',
        'padrão',
        'windows',
    )

    def __init__(self, config, state, event_bus) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus

    async def refresh(self) -> Dict[str, Any]:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_input, default_output = sd.default.device
        payload: Dict[str, Any] = {
            'default_input_index': default_input,
            'default_output_index': default_output,
            'devices': [],
        }
        for index, device in enumerate(devices):
            host_name = ''
            host_api_index = device.get('hostapi')
            if isinstance(host_api_index, int) and 0 <= host_api_index < len(hostapis):
                host_name = hostapis[host_api_index].get('name', '')
            payload['devices'].append({
                'index': index,
                'name': device.get('name', ''),
                'host_name': host_name,
                'max_input_channels': int(device.get('max_input_channels', 0)),
                'max_output_channels': int(device.get('max_output_channels', 0)),
                'default_samplerate': float(device.get('default_samplerate', 0.0)),
                'is_input': int(device.get('max_input_channels', 0)) > 0,
                'is_output': int(device.get('max_output_channels', 0)) > 0,
            })
        self.state.audio_devices = payload
        await self.event_bus.publish(EVENT_AUDIO_DEVICES_REFRESHED, payload)
        if self.config.get('audio.discovery.save_snapshot', True):
            snapshot_path = Path(self.config.get('audio.discovery.snapshot_path', 'data/cache/audio_devices.json'))
            if not snapshot_path.is_absolute():
                snapshot_path = Path(self.state.paths['root']) / snapshot_path
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return payload

    def _as_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(v).strip() for v in value if str(v).strip()]
        return [str(value).strip()] if str(value).strip() else []

    def _virtual_only(self) -> bool:
        return bool(self.config.get('audio.discovery.virtual_only_fallback', True))

    def _fallback_names(self, kind: str) -> list[str]:
        env_virtual = os.getenv('VIRTUAL_AUDIO_DEVICE', '').strip()
        if kind == 'output':
            names = self._as_list(self.config.get('audio.discovery.virtual_output_names', []))
            if env_virtual:
                names.insert(0, env_virtual)
            configured = self.config.get('audio.devices.output.device_name', '')
        else:
            names = self._as_list(self.config.get('audio.discovery.virtual_input_names', []))
            configured = self.config.get('audio.devices.input.mic_device_name', '')
        if configured:
            names.insert(0, str(configured).strip())
        # dedup preservando ordem
        out: list[str] = []
        seen: set[str] = set()
        for name in names:
            key = name.lower()
            if key and key not in seen:
                seen.add(key)
                out.append(name)
        return out

    def _looks_blocked(self, item: Dict[str, Any]) -> bool:
        haystack = f"{item.get('name', '')} {item.get('host_name', '')}".lower()
        return any(term in haystack for term in self.BLOCKED_FALLBACK_TERMS)

    def _looks_virtual_cable(self, item: Dict[str, Any], kind: str) -> bool:
        name = str(item.get('name', '')).lower()
        host = str(item.get('host_name', '')).lower()
        haystack = f'{name} {host}'
        names = [n.lower() for n in self._fallback_names(kind)]
        if any(n and n in name for n in names):
            return True
        # Heurística segura: aceita VB-Audio/CABLE/virtual, rejeitando SteelSeries etc.
        virtual_terms = ('vb-audio', 'vb audio', 'virtual cable', 'vb-cable', 'vbcable', 'cable input', 'cable output')
        return any(term in haystack for term in virtual_terms)

    def _find_by_index_or_name(
        self,
        candidates: List[Dict[str, Any]],
        configured_index: Any,
        configured_name: str,
        configured_host_name: str,
        *,
        kind: str,
    ) -> int | None:
        # Índice configurado só é aceito se realmente apontar para dispositivo virtual
        # quando virtual_only_fallback estiver ligado. Isso impede cair em SteelSeries
        # depois de o Windows renumerar os devices.
        if configured_index not in (None, ''):
            try:
                wanted = int(configured_index)
            except Exception:
                wanted = None
            if wanted is not None:
                for item in candidates:
                    if item['index'] == wanted:
                        if not self._virtual_only() or self._looks_virtual_cable(item, kind):
                            return item['index']
                        return None

        name = (configured_name or '').strip().lower()
        host = (configured_host_name or '').strip().lower()
        if name:
            for item in candidates:
                if name in item['name'].lower() and (not host or host in item['host_name'].lower()):
                    return item['index']

        for fallback_name in self._fallback_names(kind):
            needle = fallback_name.lower()
            for item in candidates:
                if needle and needle in item['name'].lower():
                    return item['index']

        if self._virtual_only():
            for item in candidates:
                if self._looks_virtual_cable(item, kind) and not self._looks_blocked(item):
                    return item['index']

        return None

    def _input_virtual_allowed(self) -> bool:
        # Entrada/STT normalmente precisa ser microfone REAL. Se deixar CABLE Output aqui,
        # a IA escuta o próprio TTS e entra em loop. Só permita virtual input se você
        # conscientemente ligar audio.discovery.allow_virtual_input_for_stt=true.
        return bool(self.config.get('audio.discovery.allow_virtual_input_for_stt', False))

    def _input_candidate_allowed(self, item: Dict[str, Any]) -> bool:
        if self._input_virtual_allowed():
            return True
        haystack = f"{item.get('name', '')} {item.get('host_name', '')}".lower()
        blocked = (
            'cable output',
            'cable-a output',
            'cable-b output',
            'vb-audio',
            'vb audio',
            'virtual cable',
            'vb-cable',
            'vbcable',
        )
        return not any(term in haystack for term in blocked)

    def resolve_input_device(self) -> int | None:
        devices = self.state.audio_devices.get('devices', [])
        input_devices = [d for d in devices if d['is_input'] and self._input_candidate_allowed(d)]
        configured_index = self.config.get('audio.devices.input.mic_device_index', self.config.get('audio.input.mic_device_index'))
        configured_name = self.config.get('audio.devices.input.mic_device_name', '')
        configured_host_name = self.config.get('audio.devices.input.mic_host_name', '')

        # Índice configurado só vale se não for cabo virtual bloqueado para STT.
        if configured_index not in (None, ''):
            try:
                wanted = int(configured_index)
            except Exception:
                wanted = None
            if wanted is not None:
                for item in devices:
                    if item.get('index') == wanted and item.get('is_input'):
                        if self._input_candidate_allowed(item):
                            return int(item['index'])
                        return None

        # Nome configurado só vale se passar no filtro anti-loop.
        if str(configured_name or '').strip():
            name = str(configured_name).strip().lower()
            host = str(configured_host_name or '').strip().lower()
            for item in input_devices:
                if name in str(item.get('name', '')).lower() and (not host or host in str(item.get('host_name', '')).lower()):
                    return int(item['index'])

        # Para entrada, pode usar o microfone padrão desde que não seja virtual.
        default_input = self.state.audio_devices.get('default_input_index')
        if isinstance(default_input, int) and default_input >= 0:
            for item in input_devices:
                if item.get('index') == default_input:
                    return int(default_input)

        return int(input_devices[0]['index']) if input_devices else None

    def resolve_output_device(self) -> int | None:
        devices = self.state.audio_devices.get('devices', [])
        output_devices = [d for d in devices if d['is_output']]
        configured_index = self.config.get('audio.devices.output.device_index', self.config.get('audio.output.device_index'))
        configured_name = self.config.get('audio.devices.output.device_name', '')
        configured_host_name = self.config.get('audio.devices.output.host_name', '')
        resolved = self._find_by_index_or_name(
            output_devices,
            configured_index,
            configured_name,
            configured_host_name,
            kind='output',
        )
        if resolved is not None:
            return resolved
        if self._virtual_only():
            return None
        if self.config.get('audio.discovery.prefer_default_on_missing', False):
            default_output = self.state.audio_devices.get('default_output_index')
            if isinstance(default_output, int) and default_output >= 0:
                return default_output
        return output_devices[0]['index'] if output_devices else None
