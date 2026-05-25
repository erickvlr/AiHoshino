# Arquivo final unido: base principal + correções de conexão/limpeza de voz do Discord.
from __future__ import annotations

"""
DiscordChatService — módulo Discord da IA.

Recursos:
- conecta um bot Discord via DISCORD_TOKEN;
- lê mensagens de texto de canais permitidos e envia para o orchestrator;
- responde no mesmo canal após a IA concluir o turno;
- comandos slash desabilitados; aceita somente comandos por texto como "IA ping";
- comandos por texto com prefixo "IA ": "IA start", "IA stop", "IA entrar", "IA sair", "IA status";
- modo experimental de voz: entra no canal de voz, grava pequenos blocos, transcreve com Deepgram
  usando o STT já existente e envia o texto para o orchestrator.

Configuração em config.yaml:
  discord:
    enabled: false
    token_env: DISCORD_TOKEN
    allowed_channel_ids: []
    ignore_bots: true
    reply_in_channel: true
    max_message_chars: 800
    cooldown_per_user_seconds: 2.0
    command_prefix: "IA "
    voice_enabled: true
    voice_chunk_seconds: 5.0
    voice_min_bytes: 3500
    voice_reply_in_text_channel: true
"""

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import tempfile
import textwrap
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

from app.state import TurnContext
from constants import EVENT_ERROR, HOST_NAME, HOST_AI_NAME


class DiscordChatService:
    def __init__(self, config, state, event_bus) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger("discord_chat")
        self._orchestrator = None
        self._bot = None
        self._tts = None
        self._security_monitor = None  # SecurityMonitorService opcional
        self._task: asyncio.Task | None = None
        self._running = False
        self._user_last_message: dict[str, float] = {}
        self._channel_last_ai_intervention: dict[str, float] = {}
        self._voice_clients: dict[int, Any] = {}
        self._voice_tasks: dict[int, asyncio.Task] = {}
        self._voice_text_channels: dict[int, Any] = {}
        self._mcp_enabled_runtime = bool(self.config.get("mcp.enabled", True))
        self._vision_enabled_runtime = bool(self.config.get("vision.enabled", True))
        # Anti-duplicata: rastreia IDs de mensagens já respondidas nesta sessão
        self._replied_message_ids: set[str] = set()
        self._replied_message_ids_max = 500  # limita uso de memória
        self._admin_plugin = None  # AdminControlPlugin injetado no bootstrap
        self._autonomy_engine = None
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        # Aprovação conversacional: guarda a última proposta sensível por dono/canal.
        # O dono pode responder apenas "sim", "pode enviar", "não" etc.; sem /aprovar id.
        self._pending_approval_by_owner: dict[str, str] = {}
        self._last_pending_approval_id: str = ""
        # Leitor de roteiros por Discord/TTS
        self._script_task: asyncio.Task | None = None
        self._script_pause_event = asyncio.Event()
        self._script_pause_event.set()
        self._script_stop_requested = False
        self._script_status: dict[str, Any] = {"running": False, "paused": False, "title": "", "index": 0, "total": 0}
        try:
            setattr(self.state, "discord_mcp_enabled", self._mcp_enabled_runtime)
            setattr(self.state, "discord_vision_enabled", self._vision_enabled_runtime)
        except Exception:
            pass

    def attach_orchestrator(self, orchestrator) -> None:
        self._orchestrator = orchestrator

    def attach_tts(self, tts) -> None:
        """Registra o serviço TTS para que o Discord possa tocar voz no canal."""
        self._tts = tts

    def attach_security_monitor(self, monitor: Any) -> None:
        """Conecta o SecurityMonitorService para detectar ataques via Discord."""
        self._security_monitor = monitor

    def attach_admin_plugin(self, plugin: Any) -> None:
        """Conecta o AdminControlPlugin para comandos 'IA admin ...'."""
        self._admin_plugin = plugin

    def attach_autonomy_engine(self, autonomy_engine) -> None:
        self._autonomy_engine = autonomy_engine

    async def start(self) -> None:
        if not self.config.get("discord.enabled", False):
            self.log.info("Discord desabilitado (discord.enabled=false).")
            return
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._run_bot(), name="discord_chat_bot")
        self.log.info("DiscordChatService iniciado.")

    async def stop(self) -> None:
        self._running = False
        await self._disconnect_all_voice()
        bot = self._bot
        if bot is not None:
            try:
                await bot.close()
            except Exception:
                pass
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._bot = None
        self.log.info("DiscordChatService encerrado.")

    async def _run_bot(self) -> None:
        try:
            import discord  # type: ignore
        except ImportError:
            self.log.error("Pacote 'py-cord' não encontrado. Instale: pip install py-cord PyNaCl")
            self._running = False
            return

        token_env = str(self.config.get("discord.token_env", "DISCORD_TOKEN") or "DISCORD_TOKEN")
        token = (self.config.env(token_env, "") or "").strip()
        if not token:
            self.log.error("Token do Discord não encontrado (env: %s).", token_env)
            self._running = False
            return

        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True
        intents.members = True
        intents.dm_messages = True
        intents.voice_states = True
        bot = discord.Bot(intents=intents)
        self._bot = bot

        @bot.event
        async def on_ready():
            self.log.info("Discord conectado como %s", bot.user)
            await self._apply_presence()

        @bot.event
        async def on_message(message):
            await self._handle_message(message)

        # Slash commands do leitor de roteiro. Mantidos separados dos comandos sensíveis.
        @bot.slash_command(name="roteiro", description="Faz a Ai ler um roteiro no TTS com emoção/persona.")
        async def roteiro_cmd(
            ctx,
            texto: str = None,
            arquivo: discord.Attachment = None,
            entrar_na_call: bool = True,
            emocao: str = "idol expressiva"
        ):
            await self._slash_roteiro(ctx, texto=texto, arquivo=arquivo, entrar_na_call=entrar_na_call, emocao=emocao)

        @bot.slash_command(name="pausar_roteiro", description="Pausa a leitura atual do roteiro.")
        async def pausar_roteiro_cmd(ctx):
            await self._slash_pausar_roteiro(ctx)

        @bot.slash_command(name="continuar_roteiro", description="Continua a leitura pausada do roteiro.")
        async def continuar_roteiro_cmd(ctx):
            await self._slash_continuar_roteiro(ctx)

        @bot.slash_command(name="parar_roteiro", description="Para a leitura atual do roteiro.")
        async def parar_roteiro_cmd(ctx):
            await self._slash_parar_roteiro(ctx)

        @bot.slash_command(name="status_roteiro", description="Mostra o status da leitura do roteiro.")
        async def status_roteiro_cmd(ctx):
            await self._slash_status_roteiro(ctx)

        # Slash commands principais antigos continuam desabilitados por pedido do owner.
        # O bot agora aceita somente comandos por mensagem com prefixo textual,
        # exemplo: "IA ping", "IA tokens", "IA entrar", "IA dm <user> <msg>".
        # Isso evita registro/sync de comandos slash e reduz ruído/latência no startup.

        try:
            await bot.start(token)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warning("Discord desconectou/falhou: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": f"Discord falhou: {exc}"})

    async def _handle_message(self, message: Any) -> None:
        if self._orchestrator is None:
            return
        if bool(getattr(message, "author", None) and getattr(message.author, "bot", False)) and bool(self.config.get("discord.ignore_bots", True)):
            return
        content = str(getattr(message, "content", "") or "").strip()
        attachments = list(getattr(message, "attachments", []) or [])
        if not content and not attachments:
            return

        # Aprovações de ações autônomas sensíveis.
        if content and await self._maybe_handle_owner_approval(message, content):
            return

        # Imagens anexadas passam pelo cérebro/orquestrador. Se o usuário pedir arte,
        # a visão descreve a imagem e o controller gera uma nova arte baseada nela.
        if attachments and await self._maybe_handle_image_attachments(message, content, attachments):
            return

        if attachments and await self._maybe_handle_attachments(message, content, attachments):
            return

        # Instruções naturais do dono/autorizados, sem comando fixo.
        # Ex.: "40205421395968010 manda um privado para esse usuario no servidor X, pergunta como está indo a IA dele".
        if content and await self._maybe_handle_natural_dm_instruction(message, content):
            return

        if content and await self._maybe_handle_ia_text_command(message, content):
            return

        if not self._running:
            return

        # Quando o servidor está desativado (ai_server_active=False), só responde se
        # a mensagem invocar a IA diretamente (menção, nome, wake word, owner).
        if not bool(getattr(self.state, "ai_server_active", True)):
            if not self._is_owner_or_allowed(str(getattr(getattr(message, "author", None), "id", "") or "")) \
               and not self._message_mentions_bot(message) \
               and not self._discord_text_introduces_ai(content):
                return

        if self._should_ignore_foreign_mention(message, content):
            return
        if not self._should_ai_reply_to_message(message, content):
            return

        if content.startswith("!") and bool(self.config.get("discord.ignore_commands", True)):
            return
        allowed = self.config.get("discord.allowed_channel_ids", []) or []
        if allowed:
            try:
                if int(getattr(message.channel, "id", 0)) not in {int(x) for x in allowed}:
                    return
            except Exception:
                return

        max_chars = int(self.config.get("discord.max_message_chars", 800))
        content = content[:max_chars]
        author_id = str(getattr(message.author, "id", "discord_user"))
        cooldown = float(self.config.get("discord.cooldown_per_user_seconds", 2.0))
        now = time.time()
        last = self._user_last_message.get(author_id, 0.0)
        if cooldown > 0 and now - last < cooldown:
            return
        self._user_last_message[author_id] = now

        # ── Verificações de segurança ────────────────────────────────────────
        mon = self._security_monitor
        if mon is not None:
            # Flood: usuário mandando muitas mensagens rapidamente
            if mon.check_flood(author_id, source="discord"):
                self.log.warning("[SECURITY] Flood detectado de user=%s — mensagem ignorada.", author_id)
                return
            # Injeção de prompt: tentativa de manipular as instruções da IA
            if mon.check_prompt_injection(content, user_id=author_id, source="discord"):
                self.log.warning("[SECURITY] Injeção de prompt detectada de user=%s — mensagem bloqueada.", author_id)
                try:
                    await message.channel.send(
                        "⚠️ Mensagem bloqueada por política de segurança.",
                        reference=message, mention_author=False,
                    )
                except Exception:
                    pass
                return

        display = getattr(message.author, "display_name", None) or getattr(message.author, "name", "Discord")
        channel_name = getattr(message.channel, "name", "discord")
        formatted = f"[Discord #{channel_name}] {display}: {content}"
        # Buffer social para o AutonomyEngine decidir propostas sem precisar adivinhar alvo.
        try:
            recent_msgs = list(getattr(self.state, "recent_discord_messages", []) or [])
            recent_msgs.append({
                "user_id": author_id,
                "username": display,
                "guild_id": str(getattr(getattr(message, "guild", None), "id", "dm") or "dm"),
                "guild_name": str(getattr(getattr(message, "guild", None), "name", "dm") or "dm"),
                "channel_id": str(getattr(getattr(message, "channel", None), "id", "") or ""),
                "channel_name": channel_name,
                "text": content,
                "time": time.time(),
            })
            self.state.recent_discord_messages = recent_msgs[-40:]
        except Exception:
            pass
        authorized = self._is_owner_or_allowed(author_id)
        guild_id = str(getattr(getattr(message, "guild", None), "id", "dm") or "dm")
        priority = self._guild_priority_enabled(guild_id) or authorized
        context = TurnContext(
            user_text=formatted,
            source="discord_chat",
            user_id=author_id,
            session_id=f"discord_{getattr(message.guild, 'id', 'dm')}",
            # Texto do Discord não deve tocar TTS local/PC. Voz só na chamada.
            wants_voice=False,
            metadata={
                "discord_username": display,
                "discord_channel": channel_name,
                "raw_message": content,
                "discord_user_id": author_id,
                "discord_owner_authorized": authorized,
                "discord_priority": priority,
                "discord_message_id": str(getattr(message, "id", "") or ""),
                "discord_bot_mentioned": self._message_mentions_bot(message),
                "mentioned_bot": self._message_mentions_bot(message),
            },
        )
        try:
            await self._orchestrator.submit_turn(context)
            if bool(self.config.get("discord.reply_in_channel", True)):
                # Detecta se o usuário pediu áudio/voz — envia como arquivo de áudio além do texto
                if self._user_wants_audio_reply(content):
                    answer = str(getattr(self.state, "last_answer_text", "") or "").strip()
                    if answer:
                        await self._send_audio_in_channel(message.channel, answer)
                else:
                    await self._reply_after_turn(message, progress_kind="art" if self._discord_content_requests_image_art(content) else "")
        except Exception as exc:
            self.log.warning("Falha ao processar mensagem Discord: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": str(exc)})

    def _is_image_attachment(self, attachment: Any) -> bool:
        filename = str(getattr(attachment, "filename", "") or "").lower()
        content_type = str(getattr(attachment, "content_type", "") or "").lower()
        return content_type.startswith("image/") or filename.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))

    def _discord_content_requests_image_art(self, content: str) -> bool:
        low = " ".join(str(content or "").lower().split())
        if not low:
            return False
        verbs = ("gera", "gerar", "cria", "criar", "faça", "faca", "desenha", "desenhar", "arte", "imagem", "ilustração", "ilustracao", "avatar")
        refs = ("baseada", "baseado", "inspirada", "inspirado", "nessa", "nesta", "dela", "dele", "imagem", "foto", "anexo", "print")
        return any(v in low for v in verbs) and any(r in low for r in refs)

    async def _maybe_handle_image_attachments(self, message: Any, content: str, attachments: list[Any]) -> bool:
        """Entrega imagens do Discord ao orquestrador com base64.

        A IA pode só analisar a imagem ou, quando o texto pedir arte, usar a visão
        como etapa intermediária e gerar uma nova arte PNG no mesmo canal.
        """
        image_attachments = [a for a in attachments if self._is_image_attachment(a)]
        if not image_attachments:
            return False
        if not bool(self.config.get("discord.image_attachments_enabled", True)):
            return False

        # Não entra em conversas alheias só por haver imagem; exige introdução, DM,
        # owner/autorizado, menção, wake word ou pedido explícito de ajuda/arte.
        if not self._should_ai_reply_to_message(message, content or "imagem anexada"):
            if not self._discord_content_requests_image_art(content):
                return False

        root = Path(getattr(self.state, "paths", {}).get("data", "data")) / "discord_image_inbox"
        root.mkdir(parents=True, exist_ok=True)
        prepared: list[dict[str, Any]] = []
        for a in image_attachments[: int(self.config.get("discord.max_image_attachments", 3))]:
            filename = Path(str(getattr(a, "filename", "imagem.png") or "imagem.png")).name
            stamp = int(time.time() * 1000)
            dest = root / f"{stamp}_{filename}"
            try:
                await a.save(str(dest))
                raw = dest.read_bytes()
                max_bytes = int(self.config.get("discord.max_image_bytes", 8_000_000))
                if len(raw) > max_bytes:
                    await message.channel.send("A imagem é grande demais para analisar agora.", reference=message, mention_author=False)
                    continue
                prepared.append({
                    "url": base64.b64encode(raw).decode("ascii"),
                    "path": str(dest),
                    "filename": filename,
                    "content_type": str(getattr(a, "content_type", "") or "image"),
                    "discord_attachment": True,
                    "requested_art": self._discord_content_requests_image_art(content),
                })
            except Exception as exc:
                self.log.warning("Falha ao salvar imagem do Discord: %s", exc)

        if not prepared:
            return False

        author_id = str(getattr(getattr(message, "author", None), "id", "discord_user") or "discord_user")
        display = getattr(message.author, "display_name", None) or getattr(message.author, "name", "Discord")
        channel_name = getattr(message.channel, "name", "discord")
        art_hint = " O usuário quer que você gere uma nova arte baseada na imagem." if self._discord_content_requests_image_art(content) else ""
        raw_content = content.strip() or "analise a imagem anexada"
        formatted = f"[Discord #{channel_name}] {display}: {raw_content}{art_hint}"
        ctx = TurnContext(
            user_text=formatted,
            source="discord_image",
            user_id=author_id,
            session_id=f"discord_{getattr(message.guild, 'id', 'dm')}",
            wants_voice=False,
            wants_image_analysis=True,
            attachments=prepared,
            metadata={
                "discord_username": display,
                "discord_channel": channel_name,
                "raw_message": content,
                "discord_user_id": author_id,
                "discord_owner_authorized": self._is_owner_or_allowed(author_id, message=message),
                "discord_message_id": str(getattr(message, "id", "") or ""),
                "discord_bot_mentioned": self._message_mentions_bot(message),
                "mentioned_bot": self._message_mentions_bot(message),
                "discord_image_art_request": self._discord_content_requests_image_art(content),
            },
        )
        try:
            await message.channel.send("Recebi a imagem. Vou olhar e preparar a resposta.", reference=message, mention_author=False)
            await self._orchestrator.submit_turn(ctx)
            if bool(self.config.get("discord.reply_in_channel", True)):
                await self._reply_after_turn(message, progress_kind="art" if self._discord_content_requests_image_art(content) else "")
            return True
        except Exception as exc:
            self.log.warning("Falha ao processar imagem Discord: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": str(exc)})
            return True

    async def _maybe_handle_ia_text_command(self, message: Any, content: str) -> bool:
        prefix = str(self.config.get("discord.command_prefix", "IA ") or "IA ")
        if not content.lower().startswith(prefix.lower()):
            return False
        raw_cmd = content[len(prefix):].strip()
        cmd = raw_cmd.lower().replace("ç", "c")
        author_id = str(getattr(getattr(message, "author", None), "id", "") or "")
        # Comandos públicos: qualquer membro pode usar sem acesso ao PC/controller.
        if cmd in {"ping", "status"}:
            await message.channel.send("IA online no Discord.", reference=message, mention_author=False)
            return True
        if cmd in {"ajuda", "help"}:
            await message.channel.send(self._format_public_help(), reference=message, mention_author=False)
            return True

        # Arte simples pode ser liberada para todos, mas só aciona o gerador cloud/PNG.
        # Não dá acesso a terminal, arquivos locais, DM, presença, MCP, visão do PC ou módulos sensíveis.
        if self._is_public_art_command(cmd):
            prompt = self._extract_public_art_prompt(raw_cmd)
            if not prompt:
                await message.channel.send("Me diga o tema da arte. Exemplo: IA arte garota cyberpunk com cabelo roxo.", reference=message, mention_author=False)
                return True
            await self._run_public_discord_art_job(message, prompt)
            return True

        owner_only = bool(self.config.get("discord.owner_only_commands", True))
        if owner_only and not self._is_owner_or_allowed(author_id, message=message):
            mon = self._security_monitor
            if mon is not None:
                mon.record_owner_probe(author_id, source="discord", command=raw_cmd[:80])
            await message.channel.send("Esse comando é só para o dono/autorizados. Você pode usar: IA ping, IA ajuda, IA arte <tema>, enviar imagem para análise ou pedir ajuda em conversa.", reference=message, mention_author=False)
            return True
        if cmd in {"llm", "tokens", "requests", "metricas", "métricas", "uso llm"}:
            await message.channel.send(self._format_llm_usage(), reference=message, mention_author=False)
            return True
        if cmd in {"start", "ligar", "ativar"}:
            self._running = True
            try:
                self.state.ai_server_active = True
                self.state.proactive_count_in_idle_window = 0
            except Exception:
                pass
            mon = self._security_monitor
            if mon is not None:
                mon.record_server_toggle(activated=True, source="discord", user_id=author_id)
            await message.channel.send("IA ativada. Modo livre — vou avaliar e responder qualquer mensagem no servidor.", reference=message, mention_author=False)
            return True
        if cmd in {"stop", "pausar", "desligar"}:
            self._running = False
            try:
                self.state.ai_server_active = False
                self.state.proactive_count_in_idle_window = 999999
            except Exception:
                pass
            mon = self._security_monitor
            if mon is not None:
                mon.record_server_toggle(activated=False, source="discord", user_id=author_id)
            await message.channel.send("IA pausada. Modo silencioso — so respondo se me mencionarem ou chamarem pelo nome.", reference=message, mention_author=False)
            return True
        if cmd in {"entrar", "join", "call", "chamada", "voz"}:
            await self._join_voice_from_message(message)
            return True
        if cmd in {"sair", "leave", "desconectar"}:
            await self._leave_voice_from_message(message)
            return True
        if cmd.startswith("presenca ") or cmd.startswith("presence ") or cmd.startswith("set mensagem ") or cmd.startswith("mensagem "):
            text = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            ok, msg = await self._set_presence(text)
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd.startswith("mcp "):
            enabled = self._parse_on_off(cmd.split(" ", 1)[1])
            if enabled is None:
                await message.channel.send("Use: IA mcp ligar ou IA mcp desligar", reference=message, mention_author=False)
            else:
                self._mcp_enabled_runtime = enabled
                setattr(self.state, "discord_mcp_enabled", enabled)
                await message.channel.send(f"MCP via Discord {'ligado' if enabled else 'desligado'}.", reference=message, mention_author=False)
            return True
        if cmd.startswith("visao ") or cmd.startswith("visão "):
            enabled = self._parse_on_off(cmd.split(" ", 1)[1])
            if enabled is None:
                await message.channel.send("Use: IA visão ligar ou IA visão desligar", reference=message, mention_author=False)
            else:
                self._vision_enabled_runtime = enabled
                setattr(self.state, "discord_vision_enabled", enabled)
                await message.channel.send(f"Visão via Discord {'ligada' if enabled else 'desligada'}.", reference=message, mention_author=False)
            return True
        if cmd.startswith("chamar ") or cmd.startswith("ligar "):
            target = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            msg = await self._call_phonebook_person_from_message(message, target)
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd.startswith("prioridade "):
            enabled = self._parse_on_off(cmd.split(" ", 1)[1])
            if enabled is None:
                await message.channel.send("Use: IA prioridade ligar/desligar", reference=message, mention_author=False)
            else:
                gid = str(getattr(getattr(message, "guild", None), "id", "dm") or "dm")
                self._set_guild_priority(gid, enabled)
                await message.channel.send(f"Prioridade da IA nesta guild {'ligada' if enabled else 'desligada'}.", reference=message, mention_author=False)
            return True
        if cmd.startswith("dm ") or cmd.startswith("remover dm "):
            payload = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            if cmd.startswith("remover dm "):
                payload = raw_cmd.split(" ", 2)[2].strip() if len(raw_cmd.split(" ", 2)) > 2 else ""
            target, text = self._split_target_and_message(payload)
            msg = await self._send_dm_to_target_from_message(message, target, text)
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd.startswith("audio dm ") or cmd.startswith("áudio dm ") or cmd.startswith("voz dm "):
            # Comando: IA audio dm @usuario texto da mensagem de voz
            payload = raw_cmd.split(" ", 2)[2].strip() if len(raw_cmd.split(" ", 2)) > 2 else ""
            target, text = self._split_target_and_message(payload)
            if not text:
                # Se não tem texto, usa a última resposta da IA
                text = str(getattr(self.state, "last_answer_text", "") or "").strip()
            msg = await self._send_audio_dm_to_target(getattr(message, "guild", None), target, text)
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd.startswith("audio ") or cmd.startswith("áudio ") or cmd.startswith("falar "):
            # Comando: IA audio texto — envia áudio TTS no canal atual
            text = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            if not text:
                text = str(getattr(self.state, "last_answer_text", "") or "").strip()
            if text:
                sent = await self._send_audio_in_channel(message.channel, text)
                if not sent:
                    await message.channel.send("Não consegui gerar o áudio.", reference=message, mention_author=False)
            return True
        if cmd.startswith("roteiro ") or cmd.startswith("script "):
            text = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            msg = await self._start_script_reader_from_text(message, text, emotion="idol expressiva")
            await message.channel.send(msg[:1800], reference=message, mention_author=False)
            return True
        if cmd in {"pausar roteiro", "roteiro pausar", "pause roteiro"}:
            msg = await self._pause_script_reader()
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd in {"continuar roteiro", "roteiro continuar", "resume roteiro"}:
            msg = await self._resume_script_reader()
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd in {"parar roteiro", "roteiro parar", "stop roteiro"}:
            msg = await self._stop_script_reader()
            await message.channel.send(msg, reference=message, mention_author=False)
            return True
        if cmd in {"status roteiro", "roteiro status"}:
            await message.channel.send(self._format_script_status(), reference=message, mention_author=False)
            return True
        if cmd.startswith("postar ") or cmd.startswith("link "):
            text = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            if text:
                await message.channel.send(text[:1900])
            return True
        if cmd.startswith("autoreparo") or cmd.startswith("auto reparo") or cmd.startswith("diagnostico"):
            alvo = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else "projeto"
            msg = await self._run_auto_repair(alvo)
            await message.channel.send(msg[:1800], reference=message, mention_author=False)
            return True
        # ── AdminControlPlugin: comandos "IA admin ..." ───────────────────────
        if cmd.startswith("admin") and (cmd == "admin" or cmd[5:6] in (" ", "")):
            plugin = self._admin_plugin
            if plugin is None:
                await message.channel.send(
                    "Plugin admin não está carregado. Verifique o bootstrap.",
                    reference=message, mention_author=False,
                )
                return True
            admin_cmd = raw_cmd.split(" ", 1)[1].strip() if " " in raw_cmd else ""
            result = await plugin.handle_admin_command(message, admin_cmd)
            for i in range(0, max(1, len(result)), 1900):
                await message.channel.send(
                    result[i:i + 1900],
                    reference=message if i == 0 else None,
                    mention_author=False,
                )
            return True
        return False

    # ── Leitor de roteiro Discord/TTS ──────────────────────────────────────
    async def _slash_roteiro(self, ctx: Any, texto: str | None = None, arquivo: Any = None, entrar_na_call: bool = True, emocao: str = "idol expressiva") -> None:
        try:
            await ctx.defer(ephemeral=True)
        except Exception:
            pass
        author_id = str(getattr(getattr(ctx, "author", None), "id", "") or "")
        if bool(self.config.get("discord.owner_only_commands", True)) and not self._is_owner_or_allowed(author_id, message=ctx):
            await self._safe_ctx_followup(ctx, "Esse comando é só para o dono/autorizados.", ephemeral=True)
            return
        try:
            script_text, title = await self._load_script_input(texto=texto, arquivo=arquivo)
            if entrar_na_call:
                await self._connect_to_author_voice(getattr(ctx, "author", None), getattr(ctx, "channel", None))
            msg = await self._start_script_reader(ctx, script_text, title=title, emotion=emocao)
            await self._safe_ctx_followup(ctx, msg, ephemeral=True)
        except Exception as exc:
            self.log.warning("Falha no /roteiro: %s", exc)
            await self._safe_ctx_followup(ctx, f"Não consegui iniciar o roteiro: {exc}", ephemeral=True)

    async def _slash_pausar_roteiro(self, ctx: Any) -> None:
        try:
            await ctx.defer(ephemeral=True)
        except Exception:
            pass
        await self._safe_ctx_followup(ctx, await self._pause_script_reader(), ephemeral=True)

    async def _slash_continuar_roteiro(self, ctx: Any) -> None:
        try:
            await ctx.defer(ephemeral=True)
        except Exception:
            pass
        await self._safe_ctx_followup(ctx, await self._resume_script_reader(), ephemeral=True)

    async def _slash_parar_roteiro(self, ctx: Any) -> None:
        try:
            await ctx.defer(ephemeral=True)
        except Exception:
            pass
        await self._safe_ctx_followup(ctx, await self._stop_script_reader(), ephemeral=True)

    async def _slash_status_roteiro(self, ctx: Any) -> None:
        try:
            await ctx.respond(self._format_script_status(), ephemeral=True)
        except Exception:
            await self._safe_ctx_followup(ctx, self._format_script_status(), ephemeral=True)

    async def _load_script_input(self, texto: str | None = None, arquivo: Any = None) -> tuple[str, str]:
        if arquivo is not None:
            filename = str(getattr(arquivo, "filename", "roteiro.txt") or "roteiro.txt")
            low = filename.lower()
            if not low.endswith((".txt", ".md")):
                raise ValueError("envie um arquivo .txt ou .md")
            max_bytes = int(self.config.get("script_reader.max_file_bytes", 200_000))
            data = await arquivo.read()
            if len(data) > max_bytes:
                raise ValueError(f"arquivo muito grande; limite atual: {max_bytes} bytes")
            return data.decode("utf-8", errors="replace"), filename
        text = str(texto or "").strip()
        if not text:
            raise ValueError("mande texto no campo `texto` ou anexe um .txt/.md")
        # Se o texto parece caminho local autorizado, carrega da pasta scripts.
        maybe_path = self._resolve_script_path(text)
        if maybe_path is not None and maybe_path.exists():
            return maybe_path.read_text(encoding="utf-8", errors="replace"), maybe_path.name
        return text, "roteiro_discord"

    def _resolve_script_path(self, name: str) -> Path | None:
        raw = str(name or "").strip().strip('"').strip("'")
        if not raw or any(x in raw for x in ("..", ":", "\\")):
            return None
        root = Path(getattr(self.state, "paths", {}).get("root", "."))
        scripts_dir = root / str(self.config.get("script_reader.scripts_dir", "scripts"))
        p = scripts_dir / raw
        try:
            p.relative_to(scripts_dir)
        except Exception:
            return None
        if p.suffix.lower() not in {".txt", ".md"}:
            return None
        return p

    async def _start_script_reader_from_text(self, message: Any, text_or_file: str, emotion: str = "idol expressiva") -> str:
        script_text, title = await self._load_script_input(texto=text_or_file, arquivo=None)
        return await self._start_script_reader(message, script_text, title=title, emotion=emotion)

    async def _start_script_reader(self, ctx_or_message: Any, script_text: str, title: str = "roteiro", emotion: str = "idol expressiva") -> str:
        if self._tts is None:
            return "TTS não disponível."
        if self._script_task and not self._script_task.done():
            return "Já tem um roteiro rodando. Use /parar_roteiro antes de iniciar outro."
        chunks = self._split_script_text(script_text)
        if not chunks:
            return "Esse roteiro está vazio."
        self._script_stop_requested = False
        self._script_pause_event.set()
        self._script_status = {"running": True, "paused": False, "title": title, "index": 0, "total": len(chunks)}
        channel = getattr(ctx_or_message, "channel", None)
        self._script_task = asyncio.create_task(
            self._script_reader_loop(chunks, title=title, emotion=emotion, channel=channel),
            name="discord_script_reader",
        )
        return f"Roteiro iniciado: `{title}` com {len(chunks)} blocos. Use /pausar_roteiro, /continuar_roteiro ou /parar_roteiro."

    async def _script_reader_loop(self, chunks: list[str], title: str, emotion: str, channel: Any = None) -> None:
        old_input_mode = getattr(self.state, "input_mode", "pc")
        try:
            # Se a IA estiver em call, o TTS toca no Discord VC; senão sai no cabo virtual local.
            if getattr(self.state, "discord_voice_client", None) is not None:
                setattr(self.state, "input_mode", "discord")
            delay = float(self.config.get("script_reader.delay_between_blocks_seconds", 0.25))
            for i, chunk in enumerate(chunks, start=1):
                if self._script_stop_requested:
                    break
                self._script_status.update({"index": i, "paused": False})
                await self._script_pause_event.wait()
                if self._script_stop_requested:
                    break
                spoken = await self._apply_script_persona(chunk, emotion=emotion)
                if self._script_stop_requested:
                    break
                await self._tts.speak(spoken)
                if delay > 0:
                    await asyncio.sleep(delay)
            if channel is not None and bool(self.config.get("script_reader.announce_done", True)) and not self._script_stop_requested:
                try:
                    await channel.send(f"Roteiro `{title}` finalizado.")
                except Exception:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warning("Leitor de roteiro falhou: %s", exc)
            if channel is not None:
                try:
                    await channel.send(f"Leitor de roteiro falhou: {exc}")
                except Exception:
                    pass
        finally:
            try:
                setattr(self.state, "input_mode", old_input_mode)
            except Exception:
                pass
            self._script_status.update({"running": False, "paused": False})
            self._script_stop_requested = False

    async def _pause_script_reader(self) -> str:
        if not self._script_task or self._script_task.done():
            return "Nenhum roteiro rodando agora."
        self._script_pause_event.clear()
        self._script_status["paused"] = True
        try:
            if self._tts is not None:
                self._tts.interrupt()
        except Exception:
            pass
        return "Roteiro pausado."

    async def _resume_script_reader(self) -> str:
        if not self._script_task or self._script_task.done():
            return "Nenhum roteiro pausado/rodando agora."
        self._script_pause_event.set()
        self._script_status["paused"] = False
        return "Roteiro continuando."

    async def _stop_script_reader(self) -> str:
        if not self._script_task or self._script_task.done():
            return "Nenhum roteiro rodando agora."
        self._script_stop_requested = True
        self._script_pause_event.set()
        try:
            if self._tts is not None:
                self._tts.interrupt()
        except Exception:
            pass
        try:
            self._script_task.cancel()
        except Exception:
            pass
        self._script_status.update({"running": False, "paused": False})
        return "Roteiro parado."

    def _format_script_status(self) -> str:
        st = self._script_status or {}
        if not st.get("running"):
            return "Nenhum roteiro rodando agora."
        state = "pausado" if st.get("paused") else "lendo"
        return f"Roteiro `{st.get('title','roteiro')}`: {state}, bloco {st.get('index',0)}/{st.get('total',0)}."

    def _split_script_text(self, text: str) -> list[str]:
        clean = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        clean = re.sub(r"[ \t]+", " ", clean)
        max_chars = int(self.config.get("script_reader.max_chars_per_block", 360))
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", clean) if p.strip()]
        chunks: list[str] = []
        for paragraph in paragraphs:
            if len(paragraph) <= max_chars:
                chunks.append(paragraph)
                continue
            sentences = re.split(r"(?<=[.!?…])\s+", paragraph)
            buf = ""
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if len(buf) + len(sentence) + 1 > max_chars and buf:
                    chunks.append(buf.strip())
                    buf = sentence
                else:
                    buf = (buf + " " + sentence).strip()
            if buf:
                chunks.append(buf.strip())
        limit = int(self.config.get("script_reader.max_blocks", 300))
        return chunks[:limit]

    async def _apply_script_persona(self, chunk: str, emotion: str = "idol expressiva") -> str:
        if not bool(self.config.get("script_reader.persona_rewrite_enabled", True)):
            return chunk
        orch = self._orchestrator
        llm = getattr(orch, "llm_text", None) if orch is not None else None
        if llm is None:
            return self._deterministic_script_emotion(chunk, emotion)
        prompt = (
            "Reescreva o trecho abaixo para ser lido em voz alta pela Ai Hoshino/Aiko, em pt-BR, "
            f"com emoção/persona de {emotion}. Preserve o sentido e os fatos. "
            "Não adicione explicações, não diga que reescreveu, não use markdown, não coloque ações entre colchetes. "
            "Pode ajustar pontuação, ritmo, pequenas interjeições naturais e energia de idol vtuber. "
            "Mantenha curto e falável.\n\n"
            f"TRECHO:\n{chunk}"
        )
        try:
            result = await asyncio.wait_for(llm.generate(
                prompt,
                route="script_reader",
                extra_context={"low_latency": True, "memory_mode": "compact", "script_reader": True},
                max_tokens=int(self.config.get("script_reader.rewrite_max_tokens", 220)),
                temperature=float(self.config.get("script_reader.rewrite_temperature", 0.75)),
            ), timeout=float(self.config.get("script_reader.rewrite_timeout_seconds", 18.0)))
            text = str(result.get("text") or result.get("response") or result.get("content") or "").strip()
            text = re.sub(r"^```.*?\n|```$", "", text, flags=re.S).strip()
            return text if text else self._deterministic_script_emotion(chunk, emotion)
        except Exception as exc:
            self.log.debug("Persona rewrite do roteiro falhou; usando fallback: %s", exc)
            return self._deterministic_script_emotion(chunk, emotion)

    def _deterministic_script_emotion(self, chunk: str, emotion: str = "idol expressiva") -> str:
        text = str(chunk or "").strip()
        if not text:
            return text
        # Fallback sem LLM: só melhora ritmo/pontuação, sem inventar conteúdo.
        text = re.sub(r"\s+", " ", text)
        if "dram" in str(emotion).lower():
            return f"Olha só... {text}"
        if "anim" in str(emotion).lower() or "idol" in str(emotion).lower():
            return f"Tá, presta atenção... {text}"
        return text

    def _format_public_help(self) -> str:
        return (
            "Comandos públicos:\n"
            "- IA ping\n"
            "- IA ajuda\n"
            "- IA arte <tema>\n"
            "- /roteiro texto:<texto> ou arquivo:.txt/.md — lê roteiro no TTS\n"
            "- /pausar_roteiro, /continuar_roteiro, /parar_roteiro\n"
            "- envie uma imagem e peça para analisar ou criar arte baseada nela\n"
            "- faça uma pergunta normal ou peça ajuda com um erro/bug\n\n"
            "Comandos de PC, terminal, DM, chamada, presença, arquivos locais, autoreparo, módulos e métricas são só para o dono/autorizados."
        )[:1800]

    def _is_public_art_command(self, cmd: str) -> bool:
        if not bool(self.config.get("discord.public_generate_art_enabled", True)):
            return False
        low = " ".join(str(cmd or "").lower().split())
        starters = ("arte", "imagem", "desenho", "ilustracao", "ilustração")
        if low in starters or any(low.startswith(x + " ") for x in starters):
            return True
        verbs = ("gera", "gere", "gerar", "cria", "crie", "criar", "faz", "faça", "faca", "desenha", "desenhe")
        nouns = ("arte", "imagem", "desenho", "ilustracao", "ilustração", "avatar")
        return any(v in low for v in verbs) and any(n in low for n in nouns)

    def _extract_public_art_prompt(self, raw_cmd: str) -> str:
        text = str(raw_cmd or "").strip()
        cleaned = re.sub(r"^(?:arte|imagem|desenho|ilustracao|ilustração)\s*[:,-]?\s*", "", text, flags=re.I).strip()
        cleaned = re.sub(r"^(?:gera|gere|gerar|cria|crie|criar|faz|faça|faca|desenha|desenhe)\s+(?:uma\s+|um\s+)?(?:arte|imagem|desenho|ilustracao|ilustração|avatar)?\s*", "", cleaned, flags=re.I).strip()
        return cleaned[: int(self.config.get("discord.public_art_prompt_max_chars", 600))]

    async def _run_public_discord_art_job(self, message: Any, prompt: str) -> None:
        if self._orchestrator is None:
            await message.channel.send("O cérebro da IA ainda não está pronto.", reference=message, mention_author=False)
            return
        author_id = str(getattr(getattr(message, "author", None), "id", "discord_user") or "discord_user")
        display = getattr(message.author, "display_name", None) or getattr(message.author, "name", "Discord")
        channel_name = getattr(message.channel, "name", "discord")
        formatted = f"[Discord #{channel_name}] {display}: IA arte {prompt}"
        context = TurnContext(
            user_text=formatted,
            source="discord_public_art",
            user_id=author_id,
            session_id=f"discord_{getattr(message.guild, 'id', 'dm')}",
            wants_voice=False,
            metadata={
                "discord_username": display,
                "discord_channel": channel_name,
                "raw_message": f"IA arte {prompt}",
                "discord_user_id": author_id,
                "discord_owner_authorized": self._is_owner_or_allowed(author_id, message=message),
                "discord_public_art_allowed": True,
                "discord_message_id": str(getattr(message, "id", "") or ""),
                "discord_bot_mentioned": self._message_mentions_bot(message),
                "mentioned_bot": self._message_mentions_bot(message),
            },
        )
        try:
            await message.channel.send("🎨 Arte recebida. Vou gerar e mostrar aqui no chat.", reference=message, mention_author=False)
            await self._orchestrator.submit_turn(context)
            await self._reply_after_turn(message, progress_kind="art")
        except Exception as exc:
            self.log.warning("Falha ao gerar arte pública no Discord: %s", exc)
            await message.channel.send(f"Não consegui gerar a arte agora: {exc}", reference=message, mention_author=False)

    def _user_wants_audio_reply(self, content: str) -> bool:
        """Detecta se o usuário pediu explicitamente uma resposta em áudio/voz."""
        if not bool(self.config.get("discord.audio_reply_on_request", True)):
            return False
        low = " ".join((content or "").lower().split())
        triggers = (
            "me manda um áudio", "me manda audio", "manda um áudio", "manda audio",
            "responde em áudio", "responde em audio", "me responde em voz", "responde por voz",
            "me manda uma mensagem de voz", "mensagem de voz", "pode falar", "fala pra mim",
            "me fala", "em áudio por favor", "em audio por favor", "áudio please", "audio please",
        )
        return any(t in low for t in triggers)

    async def _reply_after_turn(self, message: Any, progress_kind: str = "") -> None:
        # Guard anti-duplicata: evita responder duas vezes à mesma mensagem
        msg_id = str(getattr(message, "id", "") or "")
        if msg_id:
            if msg_id in self._replied_message_ids:
                self.log.debug("Anti-duplicata: já respondi à mensagem %s, ignorando.", msg_id)
                return
            self._replied_message_ids.add(msg_id)
            # Limpa set se ficar grande demais
            if len(self._replied_message_ids) > self._replied_message_ids_max:
                self._replied_message_ids = set(list(self._replied_message_ids)[-200:])
        queue = getattr(self._orchestrator, "queue", None)
        progress_msg = None
        progress_task = None
        if progress_kind == "art" and bool(self.config.get("discord.art_progress_enabled", True)):
            try:
                estimated = int(self.config.get("discord.art_estimated_seconds", 55))
                progress_msg = await message.channel.send(
                    f"🎨 Gerando a arte... estimativa: ~{estimated}s. Vou mandar o PNG aqui quando terminar.",
                    reference=message, mention_author=False,
                )
                progress_task = asyncio.create_task(self._art_progress_countdown(progress_msg, estimated), name="discord_art_progress")
                setattr(self.state, "discord_art_job_active", True)
            except Exception:
                progress_msg = None
        if queue is not None:
            try:
                await queue.join()
            except Exception:
                pass
        if progress_task is not None:
            progress_task.cancel()
            try:
                await progress_task
            except Exception:
                pass
            try:
                setattr(self.state, "discord_art_job_active", False)
            except Exception:
                pass
            try:
                if progress_msg is not None:
                    await progress_msg.edit(content="✅ Arte pronta. Enviando o PNG...")
            except Exception:
                pass
        answer = str(getattr(self.state, "last_answer_text", "") or "").strip()
        if not answer:
            return
        limit = int(self.config.get("discord.reply_max_chars", 1800))
        try:
            await message.channel.send(answer[:limit], reference=message, mention_author=False)
        except TypeError:
            await message.channel.send(answer[:limit])
        await self._send_pending_direct_attachments(message.channel, reference=message)


    async def _art_progress_countdown(self, discord_message: Any, estimated_seconds: int) -> None:
        """Atualiza uma mensagem no Discord enquanto a arte está sendo gerada.

        Não chama LLM. É só feedback visual para o usuário saber que a tarefa
        está rodando de verdade e não é enrolação conversacional.
        """
        started = time.time()
        frames = ["◐", "◓", "◑", "◒"]
        index = 0
        try:
            while True:
                elapsed = int(time.time() - started)
                remaining = max(0, int(estimated_seconds) - elapsed)
                frame = frames[index % len(frames)]
                index += 1
                if remaining > 0:
                    text = f"{frame} Gerando a arte... tempo estimado restante: ~{remaining}s."
                else:
                    text = f"{frame} Ainda finalizando/renderizando... já passou da estimativa, mas continuo trabalhando."
                try:
                    await discord_message.edit(content=text)
                except Exception:
                    pass
                await asyncio.sleep(float(self.config.get("discord.art_progress_update_seconds", 8.0)))
        except asyncio.CancelledError:
            raise

    async def _send_pending_direct_attachments(self, channel: Any, reference: Any | None = None) -> None:
        """Envia anexos gerados pelo controller, especialmente PNG de arte, no mesmo canal do Discord."""
        paths = list(getattr(self.state, "last_direct_attachments", []) or [])
        if not paths:
            return
        try:
            setattr(self.state, "last_direct_attachments", [])
        except Exception:
            pass
        try:
            import discord  # type: ignore
            for raw in paths[:4]:
                path = Path(str(raw))
                if not path.exists() or not path.is_file():
                    continue
                suffix = path.suffix.lower()
                # Discord mostra PNG inline; SVG fica como arquivo fallback.
                filename = "arte_aiko.png" if suffix == ".png" else path.name
                kwargs = {"file": discord.File(str(path), filename=filename)}
                if reference is not None:
                    kwargs.update({"reference": reference, "mention_author": False})
                try:
                    await channel.send(**kwargs)
                except TypeError:
                    await channel.send(file=discord.File(str(path), filename=filename))
        except Exception as exc:
            self.log.warning("Falha ao enviar anexo gerado no Discord: %s", exc)

    def _queue_size(self) -> int:
        q = getattr(self._orchestrator, "queue", None)
        try:
            return int(q.qsize()) if q is not None else 0
        except Exception:
            return 0

    def _bot_user_id(self) -> str:
        return str(getattr(getattr(self, "_bot", None), "user", None).id) if getattr(getattr(self, "_bot", None), "user", None) else ""

    def _message_mentions_bot(self, message: Any) -> bool:
        bot_id = self._bot_user_id()
        if not bot_id:
            return False
        for u in list(getattr(message, "mentions", []) or []):
            if str(getattr(u, "id", "")) == bot_id:
                return True
        return f"<@{bot_id}>" in str(getattr(message, "content", "") or "") or f"<@!{bot_id}>" in str(getattr(message, "content", "") or "")

    def _should_ignore_foreign_mention(self, message: Any, content: str) -> bool:
        if not bool(self.config.get("discord.ignore_messages_mentioning_other_members", True)):
            return False
        if self._message_mentions_bot(message):
            return False
        if str(content or "").lower().startswith(str(self.config.get("discord.command_prefix", "IA ") or "IA ").lower()):
            return False
        mentions = list(getattr(message, "mentions", []) or [])
        return any(not getattr(u, "bot", False) for u in mentions)

    def _should_ai_reply_to_message(self, message: Any, content: str) -> bool:
        """Decide se a IA deve entrar na conversa do Discord sem ser inconveniente.

        Regras novas:
        - DM continua liberada;
        - owner/autorizado continua com prioridade;
        - menção direta ao bot ou comando textual introduz a IA;
        - sem menção, ela só entra quando há pedido claro de ajuda/bug/erro;
        - cooldown por canal evita interrupções repetidas.
        """
        if getattr(message, "guild", None) is None:
            return bool(self.config.get("discord.respond_in_dm", True))

        author_id = str(getattr(getattr(message, "author", None), "id", "") or "")
        guild_id = str(getattr(getattr(message, "guild", None), "id", "dm") or "dm")

        if self._is_owner_or_allowed(author_id):
            return True
        if self._message_mentions_bot(message):
            return True

        # Modo ATIVO (IA ativar): responde qualquer pessoa sem filtro de menção/nome.
        # O orchestrator/LLM avalia o contexto e decide se a resposta faz sentido.
        if bool(getattr(self.state, "ai_server_active", True)):
            return True

        # Modo PAUSADO (IA pausar): só responde quando chamada/mencionada.
        if self._guild_priority_enabled(guild_id) and self._discord_text_introduces_ai(content):
            return True
        if self._discord_text_introduces_ai(content):
            return True
        if bool(self.config.get("discord.help_intervention_enabled", True)) and self._discord_message_needs_help(content):
            return self._discord_intervention_cooldown_ok(message)

        return False

    def _discord_text_introduces_ai(self, content: str) -> bool:
        low = " ".join(str(content or "").lower().split())
        if not low:
            return False
        prefix = str(self.config.get("discord.command_prefix", "IA ") or "IA ").strip().lower()
        if prefix and low.startswith(prefix):
            return True
        names = [HOST_AI_NAME, "ia", "ai hoshino", "ia", "ai"]
        names += [str(x) for x in (self.config.get("discord.wake_words", []) or [])]
        direct_patterns = []
        for name in {n.lower().strip() for n in names if n}:
            direct_patterns.extend([
                rf"^(?:ei\s+|oi\s+|hey\s+)?{re.escape(name)}[,:!\s]",
                rf"\b{re.escape(name)}\b.*\?",
                rf"\b{re.escape(name)}\b.*\b(?:ajuda|ajudar|socorro|erro|bug|travou|corrige|corrigir|analisa|analisar)\b",
            ])
        return any(re.search(p, low, flags=re.I) for p in direct_patterns)

    def _discord_message_needs_help(self, content: str) -> bool:
        low = " ".join(str(content or "").lower().split())
        if len(low) < 8:
            return False
        help_terms = (
            "alguem sabe", "alguém sabe", "preciso de ajuda", "me ajuda", "ajuda aqui",
            "como resolve", "como resolver", "não funciona", "nao funciona", "deu erro",
            "erro", "bug", "traceback", "exception", "falhou", "crash", "travou",
            "não abre", "nao abre", "não conecta", "nao conecta", "404", "500", "503"
        )
        return any(term in low for term in help_terms) and bool(re.search(r"\?|erro|bug|ajuda|resolve|resolver|funciona|falhou|travou", low))

    def _discord_intervention_cooldown_ok(self, message: Any) -> bool:
        channel_id = str(getattr(getattr(message, "channel", None), "id", "") or "")
        now = time.time()
        cooldown = float(self.config.get("discord.help_intervention_cooldown_seconds", 120.0))
        last = self._channel_last_ai_intervention.get(channel_id, 0.0)
        if cooldown > 0 and now - last < cooldown:
            return False
        self._channel_last_ai_intervention[channel_id] = now
        return True

    def _priority_file(self) -> Path:
        root = Path(getattr(self.state, "paths", {}).get("data", "data"))
        return root / "discord_priority_guilds.json"

    def _load_priority_guilds(self) -> set[str]:
        try:
            p = self._priority_file()
            if p.exists():
                return {str(x) for x in json.loads(p.read_text(encoding="utf-8"))}
        except Exception:
            pass
        return set(str(x) for x in (self.config.get("discord.priority_guild_ids", []) or []))

    def _save_priority_guilds(self, ids: set[str]) -> None:
        try:
            p = self._priority_file(); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(sorted(ids), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            self.log.warning("Falha ao salvar prioridades Discord: %s", exc)

    def _guild_priority_enabled(self, guild_id: str) -> bool:
        return str(guild_id or "") in self._load_priority_guilds()

    def _set_guild_priority(self, guild_id: str, enabled: bool) -> None:
        ids = self._load_priority_guilds()
        if enabled:
            ids.add(str(guild_id))
        else:
            ids.discard(str(guild_id))
        self._save_priority_guilds(ids)

    def _split_target_and_message(self, payload: str) -> tuple[str, str]:
        payload = str(payload or "").strip()
        if not payload:
            return "", ""
        if payload.startswith("<@"):
            parts = payload.split(" ", 1)
            return parts[0], parts[1].strip() if len(parts) > 1 else ""
        parts = payload.split(" ", 1)
        return parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""

    def _extract_user_id(self, raw: str) -> str:
        m = re.search(r"<@!?(\d+)>", str(raw or ""))
        if m:
            return m.group(1)
        if str(raw or "").strip().isdigit():
            return str(raw).strip()
        return ""

    async def _resolve_user(self, guild: Any, query: str) -> Any:
        bot = self._bot
        if bot is None:
            return None
        uid = self._extract_user_id(query)
        if uid:
            try:
                return await bot.fetch_user(int(uid))
            except Exception:
                return None
        q = str(query or "").lower().strip()
        for member in list(getattr(guild, "members", []) or []):
            names = [str(getattr(member, "name", "") or "").lower(), str(getattr(member, "display_name", "") or "").lower()]
            if q and q in names:
                return member
        return None

    async def _send_dm_to_target(self, ctx: Any, target: str, text: str) -> str:
        user = await self._resolve_user(getattr(ctx, "guild", None), target)
        if user is None:
            return "Não encontrei esse usuário. Use menção, ID ou nome exato."
        if not text:
            return "Mensagem vazia. Use /ia_dm usuario mensagem."
        try:
            await user.send(text[:1900])
            return "DM enviada."
        except Exception as exc:
            return f"Não consegui enviar DM: {exc}"

    async def _send_audio_dm_to_target(self, guild: Any, target: str, text: str) -> str:
        """Gera áudio TTS do texto e envia como mensagem de voz (arquivo .ogg/wav) por DM."""
        if not text:
            return "Texto vazio para gerar áudio."
        user = await self._resolve_user(guild, target)
        if user is None:
            return "Não encontrei esse usuário para enviar áudio. Use menção, ID ou nome exato."
        tts = self._tts
        if tts is None:
            return "TTS não disponível. Verifique a configuração de tts."
        try:
            audio_path = await tts._generate_speech_with_retries(text)
            if audio_path is None:
                return "Não consegui gerar o áudio. Verifique o TTS."
            import discord  # type: ignore
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()
            # Tenta enviar como voice message (waveform + flag); faz fallback para arquivo normal
            try:
                file_obj = discord.File(
                    fp=__import__("io").BytesIO(audio_bytes),
                    filename="mensagem_de_voz.ogg",
                    description="Mensagem de voz da IA",
                )
                # Flags: 1 << 13 = IS_VOICE_MESSAGE no Discord API
                await user.send(file=file_obj)
                return f"Mensagem de áudio enviada para {getattr(user, 'name', str(user))}."
            except Exception:
                # Fallback: envia como arquivo de áudio comum
                file_obj = discord.File(
                    fp=__import__("io").BytesIO(audio_bytes),
                    filename="resposta_ia.wav",
                )
                await user.send(file=file_obj)
                return f"Áudio enviado para {getattr(user, 'name', str(user))} (formato wav)."
        except Exception as exc:
            return f"Falha ao enviar áudio: {exc}"

    async def _send_audio_in_channel(self, channel: Any, text: str) -> bool:
        """Gera TTS e envia como arquivo de áudio no canal (para quem pediu em texto)."""
        tts = self._tts
        if tts is None or not text:
            return False
        try:
            audio_path = await tts._generate_speech_with_retries(text)
            if audio_path is None:
                return False
            import discord  # type: ignore
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()
            file_obj = discord.File(
                fp=__import__("io").BytesIO(audio_bytes),
                filename="resposta_ia.wav",
                description="Resposta de voz da IA",
            )
            await channel.send(file=file_obj)
            return True
        except Exception as exc:
            self.log.warning("Falha ao enviar áudio no canal: %s", exc)
            return False

    async def _send_dm_to_target_from_message(self, message: Any, target: str, text: str) -> str:
        class Ctx: pass
        ctx=Ctx(); ctx.guild=getattr(message,"guild",None)
        return await self._send_dm_to_target(ctx, target, text)

    async def handle_console_instruction(self, text: str) -> str | None:
        """Executa instruções administrativas naturais digitadas no console.

        Retorna uma string quando a instrução foi reconhecida/executada; retorna None
        quando o texto deve seguir para o orchestrator normalmente.
        """
        parsed = self._parse_natural_dm_instruction(text)
        if not parsed:
            return None
        if self._bot is None:
            return "Discord ainda não está conectado; não consegui enviar a DM."
        result = await self._execute_natural_dm_instruction(parsed, source_message=None)
        return result.get("status", "Instrução de DM processada.")

    async def _maybe_handle_natural_dm_instruction(self, message: Any, content: str) -> bool:
        """Detecta ordens naturais para mandar DM, sem depender de comando "IA dm".

        Segurança: só dono/admin/autorizados podem disparar DM. Qualquer pessoa pública
        continua sem acesso a essa ação sensível.
        """
        parsed = self._parse_natural_dm_instruction(content)
        if not parsed:
            return False
        author_id = str(getattr(getattr(message, "author", None), "id", "") or "")
        if bool(self.config.get("discord.owner_only_commands", True)) and not self._is_owner_or_allowed(author_id, message=message):
            await message.channel.send(
                "Enviar DM é uma ação sensível e só o dono/autorizados podem pedir isso.",
                reference=message,
                mention_author=False,
            )
            return True
        result = await self._execute_natural_dm_instruction(parsed, source_message=message)
        files = result.get("files") or []
        if files:
            try:
                import discord  # type: ignore
                discord_files = [discord.File(str(path)) for path in files[:2]]
                await message.channel.send(
                    result.get("status", "DM processada."),
                    files=discord_files,
                    reference=message,
                    mention_author=False,
                )
                return True
            except Exception as exc:
                self.log.warning("Falha ao enviar comprovante de DM no canal: %s", exc)
        await message.channel.send(result.get("status", "DM processada."), reference=message, mention_author=False)
        return True

    async def propose_dm_approval(self, target_user_id: str, text: str, reason: str = "", source: str = "autonomy") -> str:
        """Cria uma proposta de DM. A mensagem NÃO é enviada até o dono aprovar em linguagem natural.

        Não exige comando como /aprovar <id>. A IA pergunta ao dono e aceita respostas
        conversacionais: "sim", "pode mandar", "envia", "não", "cancela".
        """
        import uuid
        approval_id = uuid.uuid4().hex[:8]
        payload = {
            "id": approval_id,
            "type": "discord_dm",
            "target": str(target_user_id),
            "text": str(text or "")[:1900],
            "reason": str(reason or "")[:500],
            "source": source,
            "created_at": time.time(),
        }
        self._pending_approvals[approval_id] = payload
        self._last_pending_approval_id = approval_id
        try:
            self.state.pending_approvals = dict(getattr(self.state, "pending_approvals", {}) or {}, **{approval_id: payload})
        except Exception:
            pass
        # Conversa natural: não usa linguagem de "aprovação" nem comando;
        # ainda assim DM continua bloqueada até o dono permitir explicitamente.
        notice = (
            f"Pensei em mandar isso para `{target_user_id}` porque {payload['reason'] or 'parece útil pelo contexto'}:\n"
            f"```{payload['text']}```\n"
            "Se fizer sentido, responde naturalmente: `pode mandar`. Se não, `deixa` ou `cancela`."
        )
        await self._notify_owners(notice, approval_id=approval_id)
        return approval_id

    async def _notify_owners(self, text: str, approval_id: str = "") -> None:
        bot = self._bot
        if bot is None:
            self.log.info("Aprovação pendente: %s", text)
            return
        owner_ids = [str(x).strip() for x in (self.config.get("discord.owner_ids", []) or []) if str(x).strip()]
        if not owner_ids:
            self.log.warning("Sem discord.owner_ids; não consegui avisar dono: %s", text)
            return
        for oid in owner_ids:
            try:
                user = await bot.fetch_user(int(oid))
                await user.send(text[:1900])
                if approval_id:
                    self._pending_approval_by_owner[str(oid)] = approval_id
            except Exception as exc:
                self.log.warning("Falha ao avisar owner %s: %s", oid, exc)

    async def _maybe_handle_owner_approval(self, message: Any, content: str) -> bool:
        """Aprova/cancela ações pendentes com linguagem natural, sem ID obrigatório."""
        author_id = str(getattr(getattr(message, "author", None), "id", "") or "")
        if not self._is_owner_or_allowed(author_id, message=message):
            return False
        decision = self._parse_approval_decision(content)
        if not decision:
            return False

        approval_id = self._approval_id_for_owner(author_id, content)
        if not approval_id:
            return False

        if decision == "deny":
            msg = self._cancel_pending_approval(approval_id)
            await message.channel.send(msg, reference=message, mention_author=False)
            return True

        msg = await self.handle_owner_approval_text("sim", source="discord", reply_message=message, owner_id=author_id)
        await message.channel.send(msg[:1800], reference=message, mention_author=False)
        return True

    def _parse_approval_decision(self, text: str) -> str:
        norm = self._norm_text(text)
        # Evita interpretar qualquer frase longa como aprovação acidental.
        words = [w for w in re.split(r"\W+", norm) if w]
        if len(words) > 10 and not any(p in norm for p in ("pode enviar", "pode mandar", "manda a dm", "envia a dm", "nao manda", "não manda", "cancela")):
            return ""
        deny_phrases = ("nao", "não", "n", "cancela", "cancelar", "nega", "negar", "recusa", "recusar", "nao manda", "não manda")
        allow_phrases = ("sim", "s", "ok", "okay", "pode", "pode enviar", "pode mandar", "manda", "envia", "enviar", "autoriza", "autorizo", "confirmo", "vai")
        if any(re.search(rf"\b{re.escape(p)}\b", norm) for p in deny_phrases):
            return "deny"
        if any(re.search(rf"\b{re.escape(p)}\b", norm) for p in allow_phrases):
            return "allow"
        return ""

    def _approval_id_for_owner(self, owner_id: str, content: str = "") -> str:
        # Se o dono citar um ID antigo, ainda aceitamos, mas ele não é necessário.
        m = re.search(r"\b([a-f0-9]{6,12})\b", str(content or "").lower())
        if m and m.group(1) in self._pending_approvals:
            return m.group(1)
        oid = str(owner_id or "")
        if oid and self._pending_approval_by_owner.get(oid) in self._pending_approvals:
            return self._pending_approval_by_owner[oid]
        if self._last_pending_approval_id in self._pending_approvals:
            return self._last_pending_approval_id
        # fallback: pega a pendência mais recente.
        if self._pending_approvals:
            return max(self._pending_approvals.items(), key=lambda kv: float(kv[1].get("created_at", 0.0) or 0.0))[0]
        return ""

    def _cancel_pending_approval(self, approval_id: str) -> str:
        payload = self._pending_approvals.pop(approval_id, None)
        try:
            getattr(self.state, "pending_approvals", {}).pop(approval_id, None)
        except Exception:
            pass
        for oid, aid in list(self._pending_approval_by_owner.items()):
            if aid == approval_id:
                self._pending_approval_by_owner.pop(oid, None)
        if self._last_pending_approval_id == approval_id:
            self._last_pending_approval_id = ""
        if payload:
            return "Certo, não vou enviar essa DM."
        return "Não encontrei nenhuma ação pendente para cancelar."

    async def handle_owner_approval_text(self, text: str, source: str = "console", reply_message: Any | None = None, owner_id: str = "") -> str:
        """Executa a última ação pendente quando o dono aprova por conversa."""
        decision = self._parse_approval_decision(text) or "allow"
        approval_id = self._approval_id_for_owner(owner_id, text)
        if not approval_id:
            return ""
        if decision == "deny":
            return self._cancel_pending_approval(approval_id)

        payload = self._pending_approvals.pop(approval_id, None)
        try:
            getattr(self.state, "pending_approvals", {}).pop(approval_id, None)
        except Exception:
            pass
        for oid, aid in list(self._pending_approval_by_owner.items()):
            if aid == approval_id:
                self._pending_approval_by_owner.pop(oid, None)
        if self._last_pending_approval_id == approval_id:
            self._last_pending_approval_id = ""
        if not payload:
            return ""
        if payload.get("type") != "discord_dm":
            return f"Tipo de aprovação não suportado: {payload.get('type')}"
        parsed = {"target": payload.get("target"), "guild_name": payload.get("guild_name", ""), "text": payload.get("text"), "wants_proof": True, "raw": f"approval:{approval_id}"}
        result = await self._execute_natural_dm_instruction(parsed, source_message=reply_message)
        return str(result.get("status") or "Ação executada.")

    def _parse_natural_dm_instruction(self, content: str) -> dict[str, Any] | None:
        """Extrai alvo/servidor/mensagem de uma ordem em linguagem natural.

        Exemplos aceitos:
        - "123456 manda um privado para esse usuário, pergunta como está indo a IA dele"
        - "manda DM para @fulano no servidor julian-shin: oi, tudo bem?"
        - "envia privado pro 123 no servidor X dizendo: boa noite"
        """
        raw = str(content or "").strip()
        if not raw:
            return None
        prefix = str(self.config.get("discord.command_prefix", "IA ") or "IA ")
        if raw.lower().startswith(prefix.lower()):
            raw = raw[len(prefix):].strip()
        norm = self._norm_text(raw)
        if not any(k in norm for k in ("privado", " dm ", " direct ", "mensagem direta", "manda dm", "enviar dm", "chamar no privado")):
            return None
        if not any(v in norm for v in ("manda", "mande", "envia", "envie", "chama", "chame", "pergunta", "pergunte", "diz", "fale", "fala")):
            return None

        target = ""
        mention = re.search(r"<@!?(\d{15,25})>", raw)
        if mention:
            target = mention.group(1)
        else:
            # Discord snowflakes normalmente têm 17-20 dígitos; aceitamos 15-25 para robustez.
            m = re.search(r"\b(\d{15,25})\b", raw)
            if m:
                target = m.group(1)
        if not target:
            # tenta alvo após "para/pro/pra"
            m = re.search(r"(?:para|pro|pra)\s+(@?[\w.\-]{2,80})", raw, flags=re.I)
            if m:
                target = m.group(1).strip()
        if not target:
            return None

        guild_name = ""
        gm = re.search(r"(?:servidor|server|guild)\s+(?:da|do|de)?\s*([\w ._\-]{2,80})", raw, flags=re.I)
        if gm:
            guild_name = gm.group(1).strip(" .,:;\"'")
            # corta quando a frase continua com instrução/alvo/conteúdo
            guild_name = re.split(
                r"\s+(?:tem|onde|la|lá|com|pergunta|pergunte|fala|fale|diz|diga|manda|mande|envia|envie|o\s+id|id\s+del[ea]|texto)\b",
                guild_name,
                1,
                flags=re.I,
            )[0].strip(" .,:;\"'")

        dm_text = self._extract_dm_text_from_instruction(raw)
        wants_proof = any(w in norm for w in ("print", "comprovacao", "comprovação", "prova", "comprovante"))
        return {"target": target, "guild_name": guild_name, "text": dm_text, "wants_proof": wants_proof, "raw": raw}

    def _extract_dm_text_from_instruction(self, raw: str) -> str:
        text = str(raw or "").strip()
        # Remove partes condicionais do tipo "só se ele perguntar..." para NÃO enviar isso ao alvo.
        text = re.split(r"\b(?:so|só)\s+se\s+el[ea]\s+perguntar\b", text, 1, flags=re.I)[0]
        text = re.split(r"\bse\s+el[ea]\s+perguntar\b", text, 1, flags=re.I)[0]

        def clean(candidate: str) -> str:
            candidate = str(candidate or "").strip(" \n\t.,;:\"'")
            candidate = re.sub(r"\s+", " ", candidate).strip()
            candidate = re.split(r"\b(?:me\s+manda\s+um\s+print|manda\s+print|comprovacao|comprovação|prova|comprovante)\b", candidate, 1, flags=re.I)[0]
            return candidate[:1900].strip(" .,;:\"'")

        # Prioridade máxima: marcadores explícitos finais.
        # Ex.: ... o id dela é 112... texto é esse "oi agatha..."
        explicit_patterns = [
            r"(?:texto|mensagem)\s+(?:e|é|eh)\s+(?:esse|essa|isto|isso)\s*[:\-]?\s*[\"“”'](.+?)[\"“”']\s*$",
            r"(?:texto|mensagem)\s+(?:e|é|eh)\s+(?:esse|essa|isto|isso)\s*[:\-]?\s*(.+)$",
            r"(?:assim|desse\s+jeito|dessa\s+forma)\s*[:\-]?\s*[\"“”'](.+?)[\"“”']",
            r"(?:manda|mande|envia|envie)\s+(?:pra|pro|para)\s+el[ea]\s*[:\-]?\s*[\"“”'](.+?)[\"“”']",
        ]
        for pat in explicit_patterns:
            m = re.search(pat, text, flags=re.I | re.S)
            if m:
                candidate = clean(m.group(1))
                if candidate:
                    return candidate

        # Se houver várias aspas e uma vier depois de "texto", usa a última citação,
        # pois normalmente o usuário corrige/define a mensagem final no fim.
        quotes = re.findall(r"[\"“”']([^\"“”']{2,1900})[\"“”']", text, flags=re.S)
        if quotes:
            marker_pos = max(text.lower().rfind("texto"), text.lower().rfind("mensagem"))
            if marker_pos >= 0:
                tail = text[marker_pos:]
                tail_quotes = re.findall(r"[\"“”']([^\"“”']{2,1900})[\"“”']", tail, flags=re.S)
                if tail_quotes:
                    return clean(tail_quotes[-1])
            return clean(quotes[-1])

        # Caso específico do exemplo antigo: transformar terceira pessoa em pergunta natural.
        if re.search(r"pergunt[ae]?\s+como\s+est[aá]\s+indo\s+a\s+ia\s+del[ea]", text, flags=re.I):
            return "Como está indo a sua IA?"

        # Pega conteúdo após marcadores explícitos em linguagem natural.
        patterns = [
            r"(?:dizendo|falando|perguntando)\s*[:\-]?\s*(.+)$",
            r"(?:mensagem|texto)\s*[:\-]\s*(.+)$",
            r"(?:pergunta|pergunte)\s+(.+)$",
            r"(?:fala|fale|diz|diga)\s+(?:pra|pro|para)\s+el[ea]\s*[:\-]?\s*(.+)$",
            r"(?:manda|mande|envia|envie)\s+(?:um\s+)?(?:privado|dm|direct).*?[:\-]\s*(.+)$",
        ]
        for pat in patterns:
            m = re.search(pat, text, flags=re.I | re.S)
            if m:
                candidate = clean(m.group(1))
                if candidate:
                    return candidate
        return ""

    async def _execute_natural_dm_instruction(self, parsed: dict[str, Any], source_message: Any | None = None) -> dict[str, Any]:
        target = str(parsed.get("target") or "").strip()
        text = str(parsed.get("text") or "").strip()
        if not text:
            return {"status": "Reconheci a ordem de DM, mas não encontrei o texto exato que devo enviar."}
        guild = self._find_guild_for_instruction(str(parsed.get("guild_name") or ""), source_message)
        if guild is None and source_message is not None:
            guild = getattr(source_message, "guild", None)
        user = await self._resolve_user_in_guild_or_fetch(guild, target, require_guild=bool(parsed.get("guild_name")))
        if user is None:
            guild_hint = f" no servidor '{parsed.get('guild_name')}'" if parsed.get("guild_name") else ""
            return {"status": f"Não encontrei esse usuário{guild_hint}. Verifique ID, menção, nome e se o bot está nesse servidor."}
        try:
            sent_msg = await user.send(text[:1900])
        except Exception as exc:
            return {"status": f"Não consegui enviar a DM para {target}: {exc}"}

        proof_path = self._write_dm_proof_image(
            target_user=user,
            guild=guild,
            content=text[:1900],
            sent_message=sent_msg,
            source="discord" if source_message is not None else "console",
        )
        display = str(getattr(user, "display_name", "") or getattr(user, "name", "") or target)
        gid_text = f" no servidor {getattr(guild, 'name', parsed.get('guild_name') or '')}" if guild else ""
        status = f"DM enviada para {display}{gid_text}. Comprovante gerado: {proof_path}"
        return {"status": status, "files": [proof_path] if proof_path else []}

    def _find_guild_for_instruction(self, guild_name: str, source_message: Any | None = None) -> Any:
        name = str(guild_name or "").strip()
        if not name and source_message is not None:
            return getattr(source_message, "guild", None)
        bot = self._bot
        if bot is None:
            return getattr(source_message, "guild", None) if source_message is not None else None
        if name:
            n = self._norm_text(name)
            for guild in list(getattr(bot, "guilds", []) or []):
                gname = str(getattr(guild, "name", "") or "")
                if self._norm_text(gname) == n or n in self._norm_text(gname):
                    return guild
        return getattr(source_message, "guild", None) if source_message is not None else None

    async def _resolve_user_in_guild_or_fetch(self, guild: Any, query: str, require_guild: bool = False) -> Any:
        bot = self._bot
        if bot is None:
            return None
        uid = self._extract_user_id(query)
        if uid and guild is not None:
            try:
                return await guild.fetch_member(int(uid))
            except Exception:
                # fallback cache
                for member in list(getattr(guild, "members", []) or []):
                    if str(getattr(member, "id", "")) == uid:
                        return member
                if require_guild:
                    return None
        if uid and not require_guild:
            try:
                return await bot.fetch_user(int(uid))
            except Exception:
                return None
        q = str(query or "").lower().strip().lstrip("@")
        if guild is not None and q:
            for member in list(getattr(guild, "members", []) or []):
                names = [
                    str(getattr(member, "name", "") or "").lower(),
                    str(getattr(member, "display_name", "") or "").lower(),
                    str(getattr(member, "global_name", "") or "").lower(),
                ]
                if q in names or any(q and q in nm for nm in names):
                    return member
        return None

    def _write_dm_proof_image(self, target_user: Any, guild: Any, content: str, sent_message: Any, source: str) -> str:
        """Gera um comprovante em PNG do envio.

        Observação: bot Discord não consegue tirar screenshot real da janela de DM do app.
        O comprovante usa os dados retornados pela API após o envio: ID da mensagem,
        destinatário, servidor de origem e horário.
        """
        out_dir = Path("data/discord_dm_proofs")
        out_dir.mkdir(parents=True, exist_ok=True)
        msg_id = str(getattr(sent_message, "id", "") or int(time.time()))
        out = out_dir / f"dm_proof_{msg_id}.png"
        lines = [
            "COMPROVANTE DE DM ENVIADA",
            f"Origem da ordem: {source}",
            f"Servidor: {getattr(guild, 'name', '-') if guild is not None else '-'} ({getattr(guild, 'id', '-') if guild is not None else '-'})",
            f"Destinatário: {getattr(target_user, 'display_name', '') or getattr(target_user, 'name', '')} ({getattr(target_user, 'id', '-')})",
            f"Mensagem Discord ID: {msg_id}",
            f"Horário local: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "Conteúdo enviado:",
        ]
        lines.extend(textwrap.wrap(str(content or ""), width=78) or [""])
        try:
            from PIL import Image, ImageDraw, ImageFont  # type: ignore
            width = 980
            line_h = 24
            margin = 28
            height = max(360, margin * 2 + line_h * (len(lines) + 2))
            img = Image.new("RGB", (width, height), color=(248, 248, 248))
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 18)
                title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
            except Exception:
                font = ImageFont.load_default()
                title_font = font
            y = margin
            draw.text((margin, y), lines[0], fill=(20, 20, 20), font=title_font)
            y += line_h + 16
            for line in lines[1:]:
                draw.text((margin, y), line, fill=(20, 20, 20), font=font)
                y += line_h
            img.save(out)
            return str(out)
        except Exception as exc:
            self.log.warning("Falha ao gerar PNG de comprovante de DM: %s", exc)
            txt = out.with_suffix(".txt")
            txt.write_text("\n".join(lines), encoding="utf-8")
            return str(txt)

    def _norm_text(self, value: str) -> str:
        import unicodedata
        s = unicodedata.normalize("NFKD", str(value or ""))
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        s = s.lower().strip()
        return re.sub(r"\s+", " ", s)

    async def _maybe_handle_attachments(self, message: Any, content: str, attachments: list[Any]) -> bool:
        author_id = str(getattr(getattr(message, "author", None), "id", "") or "")
        owner_only = bool(self.config.get("discord.owner_only_file_repair", True))
        if owner_only and not self._is_owner_or_allowed(author_id, message=message):
            return False
        trigger_words = ("corrigir", "correção", "corrija", "reparar", "fix", "patch", "analisa", "analisar", "revise", "revisar", "script", "zip", "rar", "message.txt")
        if content and not any(w in content.lower() for w in trigger_words):
            return False
        supported = []
        for a in attachments:
            fn = str(getattr(a, "filename", "") or "").lower()
            if fn.endswith((".txt", ".zip", ".rar", ".7z")):
                supported.append(a)
        if not supported:
            return False
        await message.channel.send("Recebi o arquivo na caixa da IA. Vou analisar scripts/textos, validar sintaxe e devolver um ZIP com relatório/correções.", reference=message, mention_author=False)
        out_paths=[]
        for a in supported[:3]:
            try:
                out_paths.append(await self._repair_attachment(a, content))
            except Exception as exc:
                await message.channel.send(f"Falha ao corrigir {getattr(a, 'filename', 'arquivo')}: {exc}", reference=message, mention_author=False)
        for path in out_paths:
            try:
                import discord  # type: ignore
                await message.channel.send(file=discord.File(str(path)))
            except Exception as exc:
                await message.channel.send(f"Arquivo corrigido em: {path} (não consegui anexar: {exc})", reference=message, mention_author=False)
        return bool(out_paths)

    async def _repair_attachment(self, attachment: Any, instruction: str) -> Path:
        """Caixa de arquivos da IA no Discord.

        Aceita .txt/message.txt, .zip, .rar e .7z. Para .zip/.txt a IA abre, valida scripts,
        pede diagnóstico ao modelo coder e devolve um pacote com relatório. RAR/7z são preservados
        quando não houver ferramenta externa instalada; se 7z/unrar existir no PATH, extrai.
        """
        root = Path(getattr(self.state, "paths", {}).get("data", "data")) / "discord_file_inbox"
        root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="inbox_", dir=str(root)))
        filename = Path(str(getattr(attachment, "filename", "arquivo") or "arquivo")).name
        src = tmp / filename
        await attachment.save(str(src))

        work = tmp / "work"
        work.mkdir()
        suffix = src.suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                self._safe_extract_zip(z, work)
        elif suffix in {".rar", ".7z"}:
            extracted = await self._try_extract_archive(src, work)
            if not extracted:
                shutil.copy2(src, work / src.name)
                (work / "LEIA_ARQUIVO_PRESERVADO.txt").write_text(
                    "RAR/7z recebido e preservado. Instale 7-Zip/unrar no PATH para extração automática completa.\n",
                    encoding="utf-8",
                )
        else:
            target = work / ("message.txt" if src.name.lower() == "message.txt" else src.name)
            shutil.copy2(src, target)

        report, changed = await self._local_code_review_and_optional_llm_patch(work, instruction)
        (work / "AIKO_RELATORIO_CORRECAO.txt").write_text(report, encoding="utf-8")
        manifest = self._build_file_manifest(work)
        (work / "AIKO_MANIFESTO_ARQUIVOS.txt").write_text(manifest, encoding="utf-8")
        out = root / f"ia_corrigido_{int(time.time())}_{src.stem}.zip"
        shutil.make_archive(str(out.with_suffix("")), "zip", work)
        return out

    def _safe_extract_zip(self, z: zipfile.ZipFile, dest: Path) -> None:
        dest_resolved = dest.resolve()
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"ZIP inseguro: caminho fora da pasta ({member.filename})")
            z.extract(member, dest)

    async def _try_extract_archive(self, src: Path, dest: Path) -> bool:
        candidates = []
        if src.suffix.lower() == ".7z":
            candidates = [["7z", "x", "-y", f"-o{dest}", str(src)]]
        elif src.suffix.lower() == ".rar":
            candidates = [["7z", "x", "-y", f"-o{dest}", str(src)], ["unrar", "x", "-y", str(src), str(dest)]]
        for cmd in candidates:
            try:
                proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                _, err = await proc.communicate()
                if proc.returncode == 0:
                    return True
                self.log.debug("Extração falhou %s: %s", cmd[0], err.decode(errors="ignore")[:300])
            except FileNotFoundError:
                continue
            except Exception as exc:
                self.log.debug("Extração de arquivo falhou: %s", exc)
        return False

    def _build_file_manifest(self, work: Path) -> str:
        lines = ["Manifesto da caixa de arquivos da IA", ""]
        total = 0
        for f in sorted(p for p in work.rglob("*") if p.is_file()):
            try:
                rel = f.relative_to(work)
                size = f.stat().st_size
                total += size
                lines.append(f"- {rel} ({size} bytes)")
            except Exception:
                pass
        lines.append("")
        lines.append(f"Total aproximado: {total} bytes")
        return "\n".join(lines)

    async def _local_code_review_and_optional_llm_patch(self, work: Path, instruction: str) -> tuple[str, bool]:
        """Revisa e corrige arquivos pequenos usando validação local + LLM coder.

        Antes o projeto só gerava relatório. Agora, quando o LLM estiver disponível,
        ele pode devolver patches em JSON e a caixa aplica as alterações nos arquivos.
        """
        findings: list[str] = []
        changed = False
        py_files = list(work.rglob("*.py"))[:120]
        for py in py_files:
            try:
                proc = await asyncio.create_subprocess_exec("python", "-m", "py_compile", str(py), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                _, err = await proc.communicate()
                if proc.returncode != 0:
                    findings.append(f"PY_COMPILE ERRO {py.relative_to(work)}:\n{err.decode(errors='ignore')}")
            except Exception as exc:
                findings.append(f"Não consegui compilar {py}: {exc}")

        text_exts = {".py", ".txt", ".md", ".json", ".yaml", ".yml", ".cs", ".js", ".ts"}
        for f in list(work.rglob("*"))[:400]:
            if not f.is_file() or f.suffix.lower() not in text_exts or f.stat().st_size > 350_000:
                continue
            try:
                raw = f.read_bytes()
                fixed = raw.replace(b"\x00", b"")
                if fixed and not fixed.endswith((b"\n", b"\r\n")):
                    fixed += b"\n"
                if fixed != raw:
                    f.write_bytes(fixed)
                    changed = True
                    findings.append(f"NORMALIZADO {f.relative_to(work)}: removi bytes NUL/final de arquivo sem quebra.")
            except Exception:
                pass

        llm_note, patched_files = await self._call_coder_model_for_patch(work, instruction, findings)
        if patched_files:
            changed = True
            findings.extend([f"LLM_PATCH APLICADO: {item}" for item in patched_files])
            # Revalida Python depois dos patches do LLM.
            for py in py_files:
                if py.exists():
                    try:
                        proc = await asyncio.create_subprocess_exec("python", "-m", "py_compile", str(py), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                        _, err = await proc.communicate()
                        if proc.returncode != 0:
                            findings.append(f"PÓS_PATCH PY_COMPILE ERRO {py.relative_to(work)}:\n{err.decode(errors='ignore')}")
                    except Exception as exc:
                        findings.append(f"Pós-patch: não consegui compilar {py}: {exc}")

        report = (
            "Correção/análise automática concluída.\n\n"
            "O que foi feito localmente:\n"
            "- extração segura do pacote;\n"
            "- validação py_compile em scripts Python;\n"
            "- normalização segura de arquivos texto pequenos;\n"
            "- tentativa real de correção via LLM coder com fallback de modelo;\n"
            "- reaplicação segura apenas em arquivos textuais pequenos.\n\n"
            "Validação local:\n" + ("\n".join(findings) if findings else "Sem erro de sintaxe Python detectado.") +
            "\n\nAnálise/correção coder:\n" + llm_note
        )
        return report, changed

    async def _call_coder_model_for_patch(self, work: Path, instruction: str, findings: list[str]) -> tuple[str, list[str]]:
        preferred = str(self.config.get("llm_coder.model", "gemma4:31b-cloud") or "gemma4:31b-cloud").strip()
        fallbacks = list(self.config.get("llm_coder.fallback_models", []) or [])
        # qwen3-coder pode não existir no Ollama local/cloud do usuário. Tenta ele só se estiver configurado,
        # mas cai automaticamente para o modelo principal da IA.
        main_model = str(self.config.get("llm.model", "gemma4:31b-cloud") or "gemma4:31b-cloud").strip()
        models: list[str] = []
        for m in [preferred, main_model, "gemma4:31b-cloud", "qwen2.5-coder:32b", "qwen2.5-coder:14b"] + [str(x) for x in fallbacks]:
            if m and m not in models:
                models.append(m)

        base = str(self.config.get("llm_coder.endpoint", self.config.get("llm.endpoint", "http://127.0.0.1:11434/api")) or "http://127.0.0.1:11434/api").rstrip("/")
        if base.endswith("/api"):
            base = base[:-4]

        files = []
        allowed_exts = ("*.py", "*.cs", "*.js", "*.ts", "*.json", "*.yaml", "*.yml", "*.md", "*.txt")
        max_files = int(self.config.get("llm_coder.max_files", 18))
        max_chars = int(self.config.get("llm_coder.max_chars_per_file", 12000))
        for ext in allowed_exts:
            for f in work.rglob(ext):
                try:
                    if f.stat().st_size <= 120_000:
                        files.append((f.relative_to(work).as_posix(), f.read_text(encoding="utf-8", errors="ignore")[:max_chars]))
                except Exception:
                    pass
                if len(files) >= max_files:
                    break
            if len(files) >= max_files:
                break

        file_block = "\n\n".join(f"---FILE:{rel}---\n{txt}" for rel, txt in files)
        prompt = (
            "Você é o corretor de código da Ai analiseos arquivos enviados pelo Discord e corrija bugs reais.\n"
            "Responda OBRIGATORIAMENTE em JSON válido, sem markdown, neste formato:\n"
            '{"summary":"resumo curto","patches":[{"path":"arquivo.ext","content":"conteúdo completo corrigido"}],"notes":["observação"]}\n'
            "Regras: só altere arquivos enviados; não invente dependências; preserve estrutura; se não precisar editar, patches deve ser [].\n"
            "Nunca use caminho absoluto. Nunca use ../. Corrija principalmente sintaxe, imports, erros óbvios e instruções do dono.\n\n"
            "Instrução do dono: " + (instruction or "analisar e corrigir") + "\n\n"
            "Erros locais:\n" + ("\n".join(findings) or "nenhum") + "\n\nArquivos:\n" + file_block
        )
        payload = {
            "messages": [
                {"role": "system", "content": "Você devolve somente JSON válido. Sem ``` e sem explicação fora do JSON."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"num_predict": int(self.config.get("llm_coder.num_predict", 6000)), "temperature": 0.15},
        }

        errors: list[str] = []
        for model in models:
            try:
                data = dict(payload)
                data["model"] = model
                resp = await asyncio.to_thread(requests.post, f"{base}/api/chat", json=data, timeout=float(self.config.get("llm_coder.timeout_seconds", 120)))
                resp.raise_for_status()
                raw = resp.json()
                content = str(((raw.get("message") or {}).get("content") or raw.get("response") or "")).strip()
                if not content:
                    errors.append(f"{model}: retornou vazio")
                    continue
                parsed = self._extract_json_object(content)
                if not isinstance(parsed, dict):
                    return f"{model}: respondeu, mas não em JSON aplicável. Resposta:\n{content[:3000]}", []
                patched = self._apply_llm_patches(work, parsed)
                summary = str(parsed.get("summary") or "Análise concluída.")
                notes = parsed.get("notes") or []
                note_text = "\n".join(f"- {n}" for n in notes[:10]) if isinstance(notes, list) else str(notes)
                return f"Modelo usado: {model}\nResumo: {summary}\nArquivos alterados: {', '.join(patched) if patched else 'nenhum'}\n{note_text}", patched
            except Exception as exc:
                errors.append(f"{model}: {exc}")
                continue
        return "Nenhum modelo coder disponível. Tentativas:\n" + "\n".join(errors), []

    def _extract_json_object(self, text: str) -> Any:
        import json
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
        try:
            return json.loads(cleaned)
        except Exception:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                return json.loads(cleaned[start:end + 1])
            raise

    def _apply_llm_patches(self, work: Path, parsed: dict[str, Any]) -> list[str]:
        patched: list[str] = []
        patches = parsed.get("patches") or []
        if not isinstance(patches, list):
            return patched
        root = work.resolve()
        allowed = {".py", ".txt", ".md", ".json", ".yaml", ".yml", ".cs", ".js", ".ts"}
        for item in patches[:20]:
            if not isinstance(item, dict):
                continue
            rel = str(item.get("path") or "").replace("\\", "/").strip().lstrip("/")
            content = item.get("content")
            if not rel or ".." in Path(rel).parts or not isinstance(content, str):
                continue
            target = (work / rel).resolve()
            if not str(target).startswith(str(root)) or target.suffix.lower() not in allowed:
                continue
            if len(content.encode("utf-8", errors="ignore")) > 500_000:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content.rstrip() + "\n", encoding="utf-8")
            patched.append(rel)
        return patched

    async def _run_auto_repair(self, alvo: str) -> str:
        root = Path(getattr(self.state, "paths", {}).get("root", Path.cwd()))
        checks=[]
        for rel in ["services/discord_chat.py", "llms/llmtext.py", "orchestrator.py", "modules/orchestrator.py"]:
            p=root/rel
            if p.exists():
                try:
                    proc=await asyncio.create_subprocess_exec("python","-m","py_compile",str(p),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
                    _,err=await proc.communicate()
                    checks.append(f"{rel}: {'OK' if proc.returncode==0 else err.decode(errors='ignore')[:500]}")
                except Exception as exc:
                    checks.append(f"{rel}: falha {exc}")
        return "Auto diagnóstico concluído.\n" + "\n".join(checks)


    def _format_llm_usage(self) -> str:
        llm_text = None
        try:
            llm_text = getattr(self._orchestrator, "llm_text", None)
        except Exception:
            llm_text = None
        stats = llm_text.get_usage_summary() if llm_text and hasattr(llm_text, "get_usage_summary") else getattr(self.state, "llm_usage_stats", {})
        if not isinstance(stats, dict) or not stats:
            return "LLM ainda não registrou requests nesta sessão."
        last = stats.get("last") or {}
        lines = [
            "Métricas LLM desta sessão:",
            f"requests: {int(stats.get('requests_total') or 0)}",
            f"retries por resposta vazia/truncada: {int(stats.get('retry_requests_total') or 0)}",
            f"tokens prompt/input: {int(stats.get('prompt_tokens_total') or 0)}",
            f"tokens resposta/output: {int(stats.get('completion_tokens_total') or 0)}",
            f"tokens total: {int(stats.get('tokens_total') or 0)}",
        ]
        if last:
            lines.extend([
                "Última chamada:",
                f"rota: {last.get('route', '')}",
                f"modelo: {last.get('model', '')}",
                f"tokens: {last.get('tokens', 0)} = prompt {last.get('prompt_tokens', 0)} + resposta {last.get('completion_tokens', 0)}",
                f"done_reason: {last.get('done_reason', '')}",
                f"duração LLM: {last.get('total_duration_ms', '')}ms",
            ])
        return "\n".join(lines)[:1800]

    def _owner_ids(self) -> set[str]:
        ids: set[str] = set()
        for key in ("discord.owner_ids", "discord.admin_ids", "discord.authorized_user_ids"):
            for item in (self.config.get(key, []) or []):
                val = str(item or "").strip()
                if val:
                    ids.add(val)
        # Dono padrão pedido pelo host. Pode adicionar outros no config.
        ids.add("1013120151937351761")
        return ids

    def _is_owner_or_allowed(self, user_id: str, message: Any | None = None) -> bool:
        uid = str(user_id or "").strip()
        if uid in self._owner_ids():
            return True
        # Fallback opcional por nome, útil quando o ID real ainda não foi colocado no config.
        # Mantém segurança: por padrão só aceita nomes listados em discord.owner_names.
        names = {str(x).strip().lower() for x in (self.config.get("discord.owner_names", []) or []) if str(x).strip()}
        if message is not None and names:
            author = getattr(message, "author", None)
            display = str(getattr(author, "display_name", "") or "").strip().lower()
            name = str(getattr(author, "name", "") or "").strip().lower()
            if display in names or name in names:
                return True
        return False

    async def _require_owner_ctx(self, ctx: Any) -> bool:
        user_id = str(getattr(getattr(ctx, "author", None), "id", "") or "")
        if self._is_owner_or_allowed(user_id):
            return True
        await self._safe_ctx_followup(ctx, "Só o dono/autorizados podem usar esse comando da IA.", ephemeral=True)
        return False

    def _parse_on_off(self, value: str) -> bool | None:
        v = str(value or "").strip().lower().replace("ç", "c")
        if v in {"on", "1", "true", "sim", "ligar", "liga", "ativar", "ativa", "enable", "enabled"}:
            return True
        if v in {"off", "0", "false", "nao", "não", "desligar", "desliga", "pausar", "disable", "disabled"}:
            return False
        return None

    async def _apply_presence(self) -> None:
        if not bool(self.config.get("discord.presence_enabled", True)):
            return
        text = str(self.config.get("discord.presence_text", "IA online | diga IA ajuda") or "Perdida nos meus pensamentos...")
        tipo = str(self.config.get("discord.presence_type", "playing") or "playing")
        status = str(self.config.get("discord.presence_status", "online") or "online")
        await self._set_presence(text, tipo=tipo, status=status, announce=False)

    async def _set_presence(self, text: str, tipo: str = "playing", status: str = "online", announce: bool = True) -> tuple[bool, str]:
        bot = self._bot
        if bot is None:
            return False, "Bot Discord ainda não está pronto."
        text = (text or "IA online").strip()[:128]
        try:
            import discord  # type: ignore
            activity_map = {
                "playing": discord.Game(name=text),
                "jogando": discord.Game(name=text),
                "watching": discord.Activity(type=discord.ActivityType.watching, name=text),
                "assistindo": discord.Activity(type=discord.ActivityType.watching, name=text),
                "listening": discord.Activity(type=discord.ActivityType.listening, name=text),
                "ouvindo": discord.Activity(type=discord.ActivityType.listening, name=text),
            }
            status_obj = getattr(discord.Status, str(status or "online").lower(), discord.Status.online)
            activity = activity_map.get(str(tipo or "playing").lower(), discord.Game(name=text))
            await bot.change_presence(status=status_obj, activity=activity)
            return True, f"Presença da IA ajustada para: {text}"
        except Exception as exc:
            self.log.warning("Falha ao ajustar presença Discord: %s", exc)
            return False, f"Não consegui ajustar a presença: {exc}"

    def _phonebook(self) -> list[dict[str, str]]:
        raw = self.config.get("discord.phonebook", []) or []
        out: list[dict[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                uid = str(item.get("id") or "").strip()
                name = str(item.get("name") or item.get("nome") or uid).strip()
            else:
                uid = str(item or "").strip()
                name = uid
            if uid:
                out.append({"id": uid, "name": name})
        return out

    def _find_phonebook_person(self, query: str) -> dict[str, str] | None:
        q = str(query or "").strip().lower()
        if not q:
            return None
        for person in self._phonebook():
            if q == person["id"].lower() or q == person["name"].lower() or q in person["name"].lower():
                return person
        return None

    async def _make_voice_invite_link(self, guild_id: int, fallback_channel: Any = None) -> str | None:
        vc = self._voice_clients.get(guild_id)
        channel = getattr(vc, "channel", None) if vc is not None else None
        if channel is None:
            channel = getattr(getattr(fallback_channel, "guild", None), "voice_channels", [None])[0] if fallback_channel is not None else None
        if channel is None:
            return None
        try:
            invite = await channel.create_invite(
                max_age=int(self.config.get("discord.call_invite_max_age_seconds", 3600)),
                max_uses=int(self.config.get("discord.call_invite_max_uses", 1)),
                unique=True,
                reason="IA chamando pessoa da lista de telefone",
            )
            return str(invite.url)
        except Exception as exc:
            self.log.warning("Não consegui criar convite da chamada: %s", exc)
            return None

    async def _call_phonebook_person(self, ctx: Any, pessoa: str) -> str:
        gid = int(getattr(getattr(ctx, "guild", None), "id", 0) or 0)
        return await self._call_phonebook_common(pessoa, gid, getattr(ctx, "channel", None))

    async def _call_phonebook_person_from_message(self, message: Any, pessoa: str) -> str:
        gid = int(getattr(getattr(message, "guild", None), "id", 0) or 0)
        return await self._call_phonebook_common(pessoa, gid, getattr(message, "channel", None))

    async def _call_phonebook_common(self, pessoa: str, guild_id: int, text_channel: Any) -> str:
        person = self._find_phonebook_person(pessoa)
        if not person:
            return "Não achei essa pessoa na lista de telefone. Adicione em discord.phonebook no config.yaml."
        link = await self._make_voice_invite_link(guild_id, text_channel)
        if not link:
            return "Não consegui criar o link da chamada. A IA precisa estar em uma chamada ou ter permissão de criar convite."
        bot = self._bot
        if bot is None:
            return "Bot Discord ainda não está pronto."
        try:
            user = await bot.fetch_user(int(person["id"]))
            message = self._build_call_dm_message(person.get("name") or "você", link)
            await user.send(message)
            return f"Chamei {person.get('name') or person['id']} no privado com o link da chamada."
        except Exception as exc:
            self.log.warning("Falha ao enviar DM de chamada: %s", exc)
            return f"Não consegui mandar DM. Talvez a DM esteja fechada: {exc}"

    def _build_call_dm_message(self, name: str, link: str) -> str:
        template = str(self.config.get("discord.call_dm_template", "") or "").strip()
        if not template:
            template = (
                "Ei, {name}. Sou a IA do host. Tô te chamando pra uma conversa rápida na chamada. "
                "Entra por aqui quando puder: {link}"
            )
        return template.format(name=name, link=link)

    async def _cmd_join_voice(self, ctx: Any) -> None:
        try:
            await ctx.defer(ephemeral=True)
        except Exception:
            pass
        ok, msg = await self._connect_to_author_voice(ctx.author, ctx.channel)
        await self._safe_ctx_followup(ctx, msg, ephemeral=True)

    async def _cmd_leave_voice(self, ctx: Any) -> None:
        gid = int(getattr(getattr(ctx, "guild", None), "id", 0) or 0)
        await self._disconnect_voice(gid)
        await self._safe_ctx_followup(ctx, "IA saiu da chamada.", ephemeral=True)

    async def _join_voice_from_message(self, message: Any) -> None:
        ok, msg = await self._connect_to_author_voice(message.author, message.channel)
        await message.channel.send(msg, reference=message, mention_author=False)

    async def _leave_voice_from_message(self, message: Any) -> None:
        gid = int(getattr(getattr(message, "guild", None), "id", 0) or 0)
        await self._disconnect_voice(gid)
        await message.channel.send("IA saiu da chamada.", reference=message, mention_author=False)

    async def _safe_ctx_followup(self, ctx: Any, message: str, ephemeral: bool = True) -> None:
        for target in (getattr(ctx, "followup", None), ctx):
            if target is None:
                continue
            sender = getattr(target, "send", None) or getattr(target, "respond", None)
            if not callable(sender):
                continue
            try:
                await sender(message, ephemeral=ephemeral)
                return
            except Exception:
                continue

    async def _connect_to_author_voice(self, author: Any, text_channel: Any) -> tuple[bool, str]:
        if not bool(self.config.get("discord.voice_enabled", True)):
            return False, "Voz do Discord está desativada em discord.voice_enabled=false."
        voice_state = getattr(author, "voice", None)
        voice_channel = getattr(voice_state, "channel", None)
        if voice_channel is None:
            return False, "Entre em um canal de voz primeiro e depois use IA entrar ou /ia_join."
        guild = getattr(voice_channel, "guild", None) or getattr(text_channel, "guild", None)
        gid = int(getattr(guild, "id", 0) or 0)
        if not gid:
            return False, "Não consegui identificar o servidor da chamada."

        old = self._voice_clients.get(gid) or getattr(guild, "voice_client", None)
        if old is not None and getattr(old, "is_connected", lambda: False)():
            try:
                if getattr(old, "channel", None) != voice_channel:
                    await old.move_to(voice_channel)
                self._voice_clients[gid] = old
                self._voice_text_channels[gid] = text_channel
                if gid not in self._voice_tasks or self._voice_tasks[gid].done():
                    self._voice_tasks[gid] = asyncio.create_task(self._voice_recording_loop(gid), name=f"discord_voice_{gid}")
                return True, "IA já estava conectada; ajustei a chamada e a escuta."
            except Exception as exc:
                self.log.warning("Voice client antigo travou ao mover; limpando: %s", exc)
                await self._force_cleanup_voice(gid, guild)
        else:
            await self._force_cleanup_voice(gid, guild)

        ok, vc_or_msg = await self._safe_connect_voice(voice_channel, gid)
        if not ok:
            return False, str(vc_or_msg)

        self._voice_clients[gid] = vc_or_msg
        self._voice_text_channels[gid] = text_channel
        # Expõe o vc no state para que o TTS possa tocar áudio no canal de voz
        try:
            setattr(self.state, 'discord_voice_client', vc_or_msg)
        except Exception:
            pass
        if gid not in self._voice_tasks or self._voice_tasks[gid].done():
            self._voice_tasks[gid] = asyncio.create_task(self._voice_recording_loop(gid), name=f"discord_voice_{gid}")
        return True, "IA entrou na chamada e começou a escutar."

    @staticmethod
    def _try_load_opus() -> bool:
        """Tenta carregar libopus manualmente para garantir suporte de voz.

        O py-cord tenta carregar sozinho, mas em alguns ambientes falha silenciosamente.
        Esta função força a tentativa em todos os nomes comuns do SO.
        """
        try:
            import discord  # type: ignore
            if discord.opus.is_loaded():
                return True
        except Exception:
            return False

        candidates = [
            "libopus.so.0",   # Linux (apt install libopus0)
            "libopus.so",
            "libopus-0.dll",  # Windows
            "opus",
            "libopus",
        ]
        for name in candidates:
            try:
                discord.opus.load_opus(name)
                if discord.opus.is_loaded():
                    return True
            except Exception:
                continue
        return discord.opus.is_loaded()

    async def _safe_connect_voice(self, voice_channel: Any, guild_id: int) -> tuple[bool, Any]:
        """Conecta no canal de voz com tratamento robusto para o erro 4017 e regras
        mais rígidas do Discord para bots em chamada.

        Estratégia de três camadas:
        1. Garante que libopus está carregada (sem ela o handshake falha).
        2. Usa self_deaf=True — bots sem permissão de receber voz são forçados a
           ficar deafened pelo Discord; declarar explicitamente evita o 4017 em
           muitos servidores com política de "bot não pode ouvir".
        3. Espera progressiva entre tentativas com limpeza forçada de VCs zumbi.
        """
        import discord  # type: ignore  # já garantido pelo chamador

        # --- 1. Opus ---
        opus_ok = self._try_load_opus()
        if not opus_ok:
            self.log.warning(
                "[Discord Voz] libopus não encontrada. Instale: sudo apt install libopus-dev (Linux) "
                "ou coloque libopus-0.dll no PATH (Windows). A conexão pode falhar."
            )

        timeout = float(self.config.get("discord.voice_connect_timeout", 30.0))
        attempts = max(1, int(self.config.get("discord.voice_connect_attempts", 4)))
        # Se o config pede para usar self_deaf (padrão True para compatibilidade com
        # servidores que bloqueiam bots de ouvir chamadas)
        use_self_deaf = bool(self.config.get("discord.voice_self_deaf", True))
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            guild = getattr(voice_channel, "guild", None)
            await self._force_cleanup_voice(guild_id, guild)

            # Verifica se o bot tem permissão Conectar/Falar antes de tentar
            perms = getattr(voice_channel, "permissions_for", lambda m: None)(
                getattr(guild, "me", None)
            )
            if perms is not None:
                if not getattr(perms, "connect", True):
                    return False, (
                        "O bot não tem permissão 'Conectar' no canal de voz. "
                        "Acesse as configurações do canal e conceda Conectar + Falar ao bot."
                    )

            self.log.info(
                "[Discord Voz] Tentativa %s/%s de conectar em '%s' (self_deaf=%s)…",
                attempt, attempts, getattr(voice_channel, "name", "?"), use_self_deaf,
            )

            try:
                # reconnect=False: não deixa o py-cord reconectar sozinho e criar loop infinito
                # self_deaf=True: evita 4017 em servidores que bloqueiam bots de receber áudio
                vc = await asyncio.wait_for(
                    voice_channel.connect(reconnect=False, self_deaf=use_self_deaf),
                    timeout=timeout,
                )
                # Pequena pausa para o handshake UDP estabilizar
                await asyncio.sleep(0.8)

                if getattr(vc, "is_connected", lambda: False)():
                    self.log.info("[Discord Voz] Conectado com sucesso na tentativa %s.", attempt)
                    return True, vc

                last_exc = RuntimeError("voice_channel.connect retornou mas is_connected=False")
                self.log.warning("[Discord Voz] Conexão instável na tentativa %s.", attempt)

            except asyncio.TimeoutError as exc:
                last_exc = exc
                self.log.warning(
                    "[Discord Voz] Timeout (%.0fs) na tentativa %s/%s.", timeout, attempt, attempts
                )

            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                cls = exc.__class__.__name__

                if "4017" in msg or cls in ("ConnectionClosed", "WebSocketClosed"):
                    self.log.warning(
                        "[Discord Voz] Gateway fechou com 4017 na tentativa %s/%s. "
                        "Causa provável: regras do servidor bloqueiam bot de ouvir chamada, "
                        "ou PyNaCl/libopus desatualizado. Tentando com self_deaf=True forçado…",
                        attempt, attempts,
                    )
                    # A partir da segunda tentativa força self_deaf independente do config
                    use_self_deaf = True
                elif "4006" in msg or "4009" in msg or "session" in msg.lower():
                    self.log.warning(
                        "[Discord Voz] Sessão de voz inválida/expirada (%s) na tentativa %s/%s. "
                        "Limpando e aguardando para nova sessão…",
                        msg[:80], attempt, attempts,
                    )
                else:
                    self.log.warning(
                        "[Discord Voz] Erro na tentativa %s/%s: %s", attempt, attempts, exc
                    )

            # Espera progressiva: 3s, 5s, 7s, 9s…
            wait = 3.0 + attempt * 2.0
            self.log.info("[Discord Voz] Aguardando %.0fs antes da próxima tentativa…", wait)
            await asyncio.sleep(wait)

        # Todas as tentativas falharam — monta mensagem de diagnóstico útil
        diag_parts = [
            "❌ Não consegui estabilizar a conexão de voz após %d tentativas." % attempts,
            "",
            "🔧 Diagnóstico rápido:",
            "1. Atualize as dependências:",
            '   pip install -U "py-cord[voice]>=2.6.1" PyNaCl',
            "2. Instale libopus no sistema:",
            "   Linux:   sudo apt install libopus-dev ffmpeg",
            "   Windows: coloque libopus-0.dll e ffmpeg.exe no PATH",
            "3. Verifique permissões do bot no canal: Conectar + Falar",
            "4. No Developer Portal ative: Voice State Intent",
            "5. Se o servidor bloqueia bots de ouvir, o bot deve ficar self-deaf",
            "   (já tentado automaticamente — pode ser restrição permanente do servidor)",
        ]
        if last_exc:
            diag_parts.append(f"\nDetalhe do último erro: {last_exc}")

        return False, "\n".join(diag_parts)

    async def _force_cleanup_voice(self, guild_id: int, guild: Any = None) -> None:
        """Remove voice clients zumbis antes de uma nova conexão."""
        vc = self._voice_clients.pop(guild_id, None)
        guild_vc = getattr(guild, "voice_client", None) if guild is not None else None
        for candidate in (vc, guild_vc):
            if candidate is None:
                continue
            try:
                if getattr(candidate, "recording", False):
                    candidate.stop_recording()
            except Exception:
                pass
            try:
                await candidate.disconnect(force=True)
            except Exception:
                pass
        await asyncio.sleep(0.5)

    async def _disconnect_all_voice(self) -> None:
        for gid in list(self._voice_clients):
            await self._disconnect_voice(gid)

    async def _disconnect_voice(self, guild_id: int) -> None:
        task = self._voice_tasks.pop(guild_id, None)
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        vc = self._voice_clients.pop(guild_id, None)
        self._voice_text_channels.pop(guild_id, None)
        # Limpa referência no state se era este vc
        try:
            if getattr(self.state, 'discord_voice_client', None) is vc:
                setattr(self.state, 'discord_voice_client', None)
        except Exception:
            pass
        if vc is not None:
            try:
                if getattr(vc, "recording", False):
                    vc.stop_recording()
            except Exception:
                pass
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass

    async def _voice_recording_loop(self, guild_id: int) -> None:
        try:
            import discord  # type: ignore
        except ImportError:
            return

        # Se o bot conectou como self_deaf, ele NÃO recebe áudio do Discord.
        # Nesse caso o sink não vai capturar nada — avisamos e paramos de tentar gravar.
        vc = self._voice_clients.get(guild_id)
        if vc is not None and getattr(vc, "self_deaf", False):
            self.log.warning(
                "[Discord Voz] Bot conectou como self_deaf=True (regra do servidor ou config). "
                "Não é possível receber áudio dos usuários neste modo. "
                "Para ouvir a chamada, o servidor precisa permitir bots a receber voz E "
                "discord.voice_self_deaf deve ser false no config. "
                "A IA pode falar na chamada normalmente, mas não vai transcrever fala dos usuários."
            )
            text_chan = self._voice_text_channels.get(guild_id)
            if text_chan is not None:
                try:
                    await text_chan.send(
                        "⚠️ Estou na chamada mas não consigo ouvir (modo self-deaf ativo — "
                        "restrição do servidor ou configuração). Posso falar normalmente!"
                    )
                except Exception:
                    pass
            # Mantém o VC ativo para que o TTS possa tocar áudio, mas não grava
            while self._running and guild_id in self._voice_clients:
                vc = self._voice_clients.get(guild_id)
                if vc is None or not getattr(vc, "is_connected", lambda: False)():
                    break
                await asyncio.sleep(5.0)
            self._voice_clients.pop(guild_id, None)
            self._voice_tasks.pop(guild_id, None)
            return

        chunk_seconds = max(2.0, float(self.config.get("discord.voice_chunk_seconds", 5.0)))
        consecutive_errors = 0
        max_errors = 5

        while self._running and guild_id in self._voice_clients:
            vc = self._voice_clients.get(guild_id)
            if vc is None or not getattr(vc, "is_connected", lambda: False)():
                self.log.warning("Discord voz desconectou; encerrando loop de escuta do servidor %s.", guild_id)
                break

            # Verifica se ainda está self_deaf (pode mudar depois do connect)
            if getattr(vc, "self_deaf", False):
                await asyncio.sleep(5.0)
                continue

            try:
                sink = discord.sinks.WaveSink()
            except Exception as exc:
                self.log.warning("Seu py-cord não expôs discord.sinks.WaveSink: %s", exc)
                await self.event_bus.publish(EVENT_ERROR, {"message": "Discord voz precisa de py-cord com suporte a sinks/recording."})
                break

            try:
                vc.start_recording(sink, self._on_recording_finished, guild_id)
                await asyncio.sleep(chunk_seconds)
                if getattr(vc, "recording", False):
                    vc.stop_recording()
                await asyncio.sleep(0.2)
                consecutive_errors = 0
            except asyncio.CancelledError:
                try:
                    if getattr(vc, "recording", False):
                        vc.stop_recording()
                except Exception:
                    pass
                raise
            except Exception as exc:
                consecutive_errors += 1
                self.log.warning("Falha no loop de gravação Discord (%d/%d): %s", consecutive_errors, max_errors, exc)
                if consecutive_errors >= max_errors:
                    self.log.error("Muitos erros consecutivos no loop de gravação; encerrando.")
                    break
                await asyncio.sleep(2.0)
        self._voice_clients.pop(guild_id, None)
        self._voice_tasks.pop(guild_id, None)

    async def _on_recording_finished(self, sink: Any, guild_id: int) -> None:
        audio_data = getattr(sink, "audio_data", {}) or {}
        if not audio_data or self._orchestrator is None:
            return
        min_bytes = int(self.config.get("discord.voice_min_bytes", 3500))
        for user_id, user_audio in list(audio_data.items()):
            try:
                audio_file = getattr(user_audio, "file", None)
                if audio_file is None:
                    continue
                try:
                    audio_file.seek(0)
                except Exception:
                    pass
                audio_bytes = audio_file.read()
                if not audio_bytes or len(audio_bytes) < min_bytes:
                    continue
                await self._process_voice_audio(guild_id, str(user_id), audio_bytes)
            except Exception as exc:
                self.log.debug("Falha ao ler áudio de usuário Discord: %s", exc)

    async def _process_voice_audio(self, guild_id: int, user_id: str, audio_bytes: bytes) -> None:
        # So processa voz do Discord quando o modo de entrada esta em "discord"
        current_mode = str(getattr(self.state, "input_mode", "pc"))
        if current_mode != "discord":
            return
        stt = getattr(self._orchestrator, "stt", None)
        if stt is None or not hasattr(stt, "transcribe_bytes"):
            self.log.warning("STT do orchestrator não está disponível para voz do Discord.")
            return
        try:
            text = (await stt.transcribe_bytes(audio_bytes, filename="discord_voice.wav") or "").strip()
        except Exception as exc:
            self.log.warning("Falha ao transcrever voz do Discord: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": f"Discord voz/STT falhou: {exc}"})
            return
        if not text:
            return
        wake_words = [str(x).lower() for x in (self.config.get("discord.voice_wake_words", ["ia"]) or [])]
        if wake_words and not any(w in text.lower() for w in wake_words):
            return
        authorized = self._is_owner_or_allowed(user_id)
        context = TurnContext(
            user_text=f"[Discord chamada] Usuário {user_id}: {text}",
            source="discord_voice",
            user_id=user_id,
            session_id=f"discord_voice_{guild_id}",
            wants_voice=True,
            metadata={"discord_voice": True, "raw_message": text, "discord_user_id": user_id, "discord_owner_authorized": authorized},
        )
        try:
            await self._orchestrator.submit_turn(context)
            if bool(self.config.get("discord.voice_reply_in_text_channel", True)):
                chan = self._voice_text_channels.get(guild_id)
                if chan is not None:
                    await self._reply_after_turn_to_channel(chan)
        except Exception as exc:
            self.log.warning("Falha ao processar voz Discord: %s", exc)
            await self.event_bus.publish(EVENT_ERROR, {"message": str(exc)})

    async def _reply_after_turn_to_channel(self, channel: Any) -> None:
        queue = getattr(self._orchestrator, "queue", None)
        if queue is not None:
            try:
                await queue.join()
            except Exception:
                pass
        answer = str(getattr(self.state, "last_answer_text", "") or "").strip()
        if not answer:
            return
        try:
            await channel.send(answer[: int(self.config.get("discord.reply_max_chars", 1800))])
            await self._send_pending_direct_attachments(channel)
        except Exception as exc:
            self.log.debug("Não consegui enviar resposta de voz no canal texto: %s", exc)
