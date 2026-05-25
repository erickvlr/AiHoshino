"""
vtube.py — Camada de acesso ao VTubeStudioService.

Expõe funções simples que o resto do projeto pode chamar sem precisar
importar VTubeStudioService diretamente. Injetado via bootstrap.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from typing import Any

log = logging.getLogger("vtube")

# ── Serviço injetado pelo bootstrap ───────────────────────────────────────────
_SERVICE: Any = None
_LOOP: asyncio.AbstractEventLoop | None = None


def inject_service(service: Any, loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Injeta o VTubeStudioService. Chamado uma vez no bootstrap."""
    global _SERVICE, _LOOP
    _SERVICE = service
    _LOOP = loop
    log.info("vtube: VTubeStudioService injetado.")


def _get_loop() -> asyncio.AbstractEventLoop | None:
    if _LOOP is not None:
        return _LOOP
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        pass
    try:
        return asyncio.get_event_loop()
    except Exception:
        return None


def _run(coro) -> Any:
    """Executa coroutine de thread síncrona (ex: emote_runner_loop)."""
    loop = _get_loop()
    if loop is None:
        return None
    if loop.is_running():
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=5.0)
        except Exception as exc:
            log.debug("vtube async error: %s", exc)
            return None
    return loop.run_until_complete(coro)


# ── Emotes por asterisco ──────────────────────────────────────────────────────
# Estado interno do sistema de emotes (alimentado pelo orchestrator/plugins).

_emote_queue: list[str] = []          # hotkey names aguardando disparo
_streaming_seen: list[str] = []        # dedup no modo streaming
_current_emote: str = ""               # último emote detectado
_emote_string: str = ""                # texto atual para análise


def set_emote_string(text: str) -> None:
    """Define o texto a ser analisado para detecção de emotes."""
    global _emote_string
    _emote_string = text or ""


def trigger_emotes_from_text() -> None:
    """
    Detecta emotes no texto atual (_emote_string) usando o VTubeStudioService
    e enfileira hotkeys para disparo.
    Usa a mesma lógica de keywords do config.yaml (vtube_studio.zwaif_emotes).
    """
    global _current_emote
    svc = _SERVICE
    if svc is None:
        return
    text = _emote_string.casefold()
    emote_name = svc._detect_emote_name(text)
    if not emote_name:
        _current_emote = ""
        return
    hotkey = (svc.config.get(f"vtube_studio.zwaif_emotes.map.{emote_name}", "") or "")
    if hotkey and hotkey not in _emote_queue:
        _current_emote = hotkey
        _emote_queue.append(hotkey)


def trigger_emotes_streaming() -> None:
    """
    Versão streaming: só enfileira emotes ainda não vistos nesta sessão.
    Chame clear_streaming() ao iniciar uma nova fala.
    """
    svc = _SERVICE
    if svc is None:
        return
    text = _emote_string.casefold()
    emote_name = svc._detect_emote_name(text)
    if not emote_name:
        return
    hotkey = (svc.config.get(f"vtube_studio.zwaif_emotes.map.{emote_name}", "") or "")
    if hotkey and hotkey not in _streaming_seen:
        _streaming_seen.append(hotkey)
        _emote_queue.append(hotkey)


def clear_streaming() -> None:
    """Limpa dedup do streaming. Chame ao iniciar nova fala."""
    _streaming_seen.clear()


# ── Runner de emotes (thread daemon) ─────────────────────────────────────────

def _emote_runner_loop() -> None:
    while True:
        time.sleep(0.001)
        if _emote_queue:
            hotkey = _emote_queue.pop()
            _fire_hotkey(hotkey)


def _fire_hotkey(hotkey: str) -> None:
    time.sleep(0.001)
    try:
        _run(_async_fire(hotkey))
    except Exception:
        time.sleep(0.002)


async def _async_fire(hotkey: str) -> None:
    svc = _SERVICE
    if svc is None or not hotkey:
        return
    try:
        if not await svc.ensure_connected():
            return
        await svc.trigger_hotkey(hotkey)
    except Exception as exc:
        log.debug("vtube: erro ao disparar hotkey '%s': %s", hotkey, exc)


def start_emote_runner() -> threading.Thread:
    """Inicia o loop de emotes em daemon thread. Chamado no bootstrap."""
    t = threading.Thread(target=_emote_runner_loop, daemon=True, name="vtube_emote_runner")
    t.start()
    log.info("vtube: emote runner iniciado.")
    return t


# ── Look level (direção do olhar) ─────────────────────────────────────────────

def change_look_level(value: float) -> None:
    """
    Dispara hotkey de look correspondente ao valor -1.0..1.0.
    Delega para VTubeStudioService.look_level().
    """
    svc = _SERVICE
    if svc is None:
        return
    _run(svc.look_level(value))


# ── API direta (async) ────────────────────────────────────────────────────────

async def apply_expression_from_text(
    user_text: str = "", answer_text: str = "", mood: str = ""
) -> str:
    """Detecta e dispara emote pelo texto. Usa lógica do VTubeStudioService."""
    svc = _SERVICE
    if svc is None:
        return ""
    try:
        return await svc.apply_expression_from_text(user_text, answer_text, mood)
    except Exception as exc:
        log.debug("vtube: apply_expression_from_text error: %s", exc)
        return ""


async def set_parameter(parameter: str, value: float, weight: float = 1.0) -> bool:
    """Injeta parâmetro de morph/expressão direto no VTube Studio."""
    svc = _SERVICE
    if svc is None:
        return False
    return await svc.set_parameter(parameter, value, weight)


async def mouth_pulse(strength: float = 0.6, seconds: float = 0.45) -> None:
    """Pulso de boca sincronizado com TTS."""
    svc = _SERVICE
    if svc is None:
        return
    await svc.mouth_pulse(strength, seconds)


async def trigger_hotkey(name: str) -> bool:
    """Dispara uma hotkey pelo nome diretamente."""
    svc = _SERVICE
    if svc is None:
        return False
    return await svc.trigger_hotkey(name)
