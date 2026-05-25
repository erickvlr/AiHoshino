from __future__ import annotations

"""
TwitchChatService — integração com chat do Twitch via IRC/WebSocket.

Lê mensagens ao vivo do chat, aplica filtros de moderação e alimenta
o orchestrator como source='twitch_chat', exatamente como a Neuro-sama faz.

Configuração mínima no config.yaml:
    twitch:
      enabled: false
      channel: "seu_canal"
      bot_username: "nome_do_bot"      # pode ser igual ao canal
      oauth_token_env: "TWITCH_OAUTH"  # token irc do bot (oauth:...)
      ignore_commands: true             # ignora msgs começando com !
      cooldown_per_user_seconds: 8.0   # evita spam de um viewer
      queue_maxsize: 60
      moderators: []                   # lista de usernames com bypass de cooldown
      max_message_chars: 300
      filter_links: true
      min_message_chars: 2
      read_only: false                 # true = só lê, não envia
      reply_prefix: ""                 # prefixo adicionado nas respostas do chat
"""

import asyncio
import logging
import re
import time
import unicodedata
from typing import Any

from constants import EVENT_ERROR

_TWITCH_IRC_URI = "wss://irc-ws.chat.twitch.tv:443"


class TwitchChatService:
    def __init__(self, config, state, event_bus) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger("twitch_chat")
        self._orchestrator = None
        self._reader_task: asyncio.Task | None = None
        self._ws = None
        self._user_last_message: dict[str, float] = {}
        self._running = False
        self._reconnect_delay = 5.0
        self._max_reconnect_delay = 60.0
        self._recent_bot_messages: list[tuple[float, str]] = []

    # ── ciclo de vida ──────────────────────────────────────────────────────

    def attach_orchestrator(self, orchestrator) -> None:
        self._orchestrator = orchestrator

    async def start(self) -> None:
        if not self.config.get("twitch.enabled", False):
            self.log.info("Twitch chat desabilitado (twitch.enabled=false). Para ativar, edite config.yaml.")
            return
        self._running = True
        self._reader_task = asyncio.create_task(self._connect_loop(), name="twitch_chat_reader")
        self.log.info("TwitchChatService iniciado.")

    async def stop(self) -> None:
        self._running = False
        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self.log.info("TwitchChatService encerrado.")

    # ── loop de conexão com reconexão automática ───────────────────────────

    async def _connect_loop(self) -> None:
        delay = self._reconnect_delay
        while self._running:
            try:
                await self._run_irc()
                delay = self._reconnect_delay  # reset em desconexão limpa
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.log.warning("Twitch IRC desconectou: %s. Reconectando em %.0fs…", exc, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 1.5, self._max_reconnect_delay)

    async def _run_irc(self) -> None:
        try:
            import websockets  # type: ignore
        except ImportError:
            self.log.error("Pacote 'websockets' não encontrado. Instale: pip install websockets")
            self._running = False
            return

        channel = str(self.config.get("twitch.channel", "") or "").lower().strip()
        bot_username = str(self.config.get("twitch.bot_username", "") or "").lower().strip() or channel
        oauth_env = str(self.config.get("twitch.oauth_token_env", "TWITCH_OAUTH") or "TWITCH_OAUTH")
        oauth = (self.config.env(oauth_env, "") or "").strip()

        if not channel:
            self.log.error("twitch.channel não configurado. Twitch chat desativado.")
            self._running = False
            return
        if not oauth:
            self.log.error(
                "Token OAuth não encontrado (env: %s). "
                "Gere em https://twitchapps.com/tmi/ e adicione ao .env. Twitch chat desativado.",
                oauth_env,
            )
            self._running = False
            return

        if not oauth.startswith("oauth:"):
            oauth = f"oauth:{oauth}"

        self.log.info("Conectando ao Twitch IRC como %s no canal #%s…", bot_username, channel)
        async with websockets.connect(_TWITCH_IRC_URI, ping_interval=30, ping_timeout=10) as ws:
            self._ws = ws
            await ws.send(f"PASS {oauth}")
            await ws.send(f"NICK {bot_username}")
            await ws.send("CAP REQ :twitch.tv/tags twitch.tv/commands")
            await ws.send(f"JOIN #{channel}")
            self.log.info("Twitch IRC conectado ao canal #%s!", channel)

            async for raw in ws:
                if not self._running:
                    break
                await self._handle_raw(raw, channel, bot_username)

    # ── processamento de mensagens ─────────────────────────────────────────

    async def _handle_raw(self, raw: str, channel: str, bot_username: str) -> None:
        raw = raw.strip()
        if not raw:
            return

        # keepalive
        if raw.startswith("PING"):
            if self._ws:
                try:
                    await self._ws.send("PONG :tmi.twitch.tv")
                except Exception:
                    pass
            return

        # parse básico de PRIVMSG
        match = re.match(
            r"(?:@(?P<tags>[^ ]+) )?:(?P<user>[^!]+)![^ ]+ PRIVMSG #(?P<chan>[^ ]+) :(?P<msg>.+)",
            raw,
        )
        if not match:
            return

        username = match.group("user").lower()
        message = match.group("msg").strip()
        tags_raw = match.group("tags") or ""

        # parse de tags (badges, display name etc.)
        tags = self._parse_tags(tags_raw)
        display_name = tags.get("display-name") or username
        badges = tags.get("badges", "")
        is_mod = tags.get("mod") == "1" or "broadcaster/" in badges

        # Se o bot_username é o mesmo canal/login do streamer, não podemos descartar
        # tudo do próprio usuário, senão host fala no próprio chat e a IA nunca responde.
        # Só ignoramos ecos de mensagens que a própria IA acabou de enviar ao IRC.
        if username == bot_username and self._is_recent_bot_echo(message):
            return
        if username == bot_username and bool(self.config.get("twitch.ignore_self_messages", False)):
            return

        # filtros de conteúdo
        if not self._passes_filters(message, username, is_mod):
            return

        self.log.debug("[Twitch] %s: %s", display_name, message)

        # encaminhar para o orchestrator
        await self._forward_to_orchestrator(display_name, message, is_mod)

    def _parse_tags(self, tags_raw: str) -> dict[str, str]:
        result: dict[str, str] = {}
        if not tags_raw:
            return result
        for part in tags_raw.split(";"):
            if "=" in part:
                k, _, v = part.partition("=")
                result[k] = v
        return result

    def _passes_filters(self, message: str, username: str, is_mod: bool) -> bool:
        cfg = self.config

        # tamanho mínimo
        min_chars = int(cfg.get("twitch.min_message_chars", 2))
        if len(message.strip()) < min_chars:
            return False

        # tamanho máximo
        max_chars = int(cfg.get("twitch.max_message_chars", 300))
        if len(message) > max_chars:
            message = message[:max_chars]

        # comandos de bot (!algo)
        if cfg.get("twitch.ignore_commands", True) and message.startswith("!"):
            return False

        # links
        if cfg.get("twitch.filter_links", True):
            if re.search(r"https?://|www\.", message, re.IGNORECASE):
                return False

        # moderadores têm bypass de cooldown
        mods = [m.lower() for m in (cfg.get("twitch.moderators") or [])]
        if is_mod or username in mods:
            return True

        # cooldown por usuário
        cooldown = float(cfg.get("twitch.cooldown_per_user_seconds", 8.0))
        now = time.time()
        last = self._user_last_message.get(username, 0.0)
        if now - last < cooldown:
            return False
        self._user_last_message[username] = now

        # limpa entradas antigas (> 5 min) para não crescer indefinidamente
        if len(self._user_last_message) > 500:
            cutoff = now - 300
            self._user_last_message = {u: t for u, t in self._user_last_message.items() if t > cutoff}

        return True

    async def _forward_to_orchestrator(self, display_name: str, message: str, is_mod: bool) -> None:
        if self._orchestrator is None:
            return

        from app.state import TurnContext

        # Formata como "ViewerName: mensagem" para o LLM ter contexto de quem falou
        formatted = f"[Chat] {display_name}: {message}"

        context = TurnContext(
            user_text=formatted,
            source="twitch_chat",
            user_id=display_name.lower(),
            session_id="twitch_live",
            wants_voice=True,
            metadata={
                "twitch_username": display_name,
                "is_mod": is_mod,
                "raw_message": message,
            },
        )
        try:
            await self._orchestrator.submit_turn(context)
            if bool(self.config.get("twitch.reply_in_chat", True)):
                await self._send_last_answer_after_turn()
        except Exception as exc:
            self.log.warning("Falha ao encaminhar msg do chat ao orchestrator: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": str(exc)})

    # ── envio de mensagem de volta ao chat ────────────────────────────────

    async def send_message(self, text: str) -> bool:
        """Envia uma mensagem de volta ao canal do Twitch."""
        if not self._ws:
            return False
        if self.config.get("twitch.read_only", False):
            return False
        channel = str(self.config.get("twitch.channel", "") or "").lower().strip()
        if not channel:
            return False
        prefix = str(self.config.get("twitch.reply_prefix", "") or "")
        full = f"{prefix}{text}" if prefix else text
        # Twitch limita a 500 chars por mensagem
        full = full[:490]
        try:
            await self._ws.send(f"PRIVMSG #{channel} :{full}")
            self._remember_bot_message(full)
            return True
        except Exception as exc:
            self.log.warning("Falha ao enviar mensagem ao Twitch: %s", exc)
            return False


    def _remember_bot_message(self, text: str) -> None:
        now = time.time()
        norm = self._normalize_echo_text(text)
        self._recent_bot_messages.append((now, norm))
        cutoff = now - float(self.config.get("twitch.bot_echo_window_seconds", 20.0))
        self._recent_bot_messages = [(t, m) for t, m in self._recent_bot_messages if t >= cutoff]

    def _is_recent_bot_echo(self, text: str) -> bool:
        now = time.time()
        norm = self._normalize_echo_text(text)
        cutoff = now - float(self.config.get("twitch.bot_echo_window_seconds", 20.0))
        self._recent_bot_messages = [(t, m) for t, m in self._recent_bot_messages if t >= cutoff]
        return any(m == norm for _, m in self._recent_bot_messages)

    def _normalize_echo_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip().lower())

    async def _send_last_answer_after_turn(self) -> None:
        orchestrator = self._orchestrator
        queue = getattr(orchestrator, "queue", None)
        if queue is not None:
            try:
                await queue.join()
            except Exception:
                pass
        answer = str(getattr(self.state, "last_answer_text", "") or "").strip()
        if answer:
            await self.send_message(answer)
