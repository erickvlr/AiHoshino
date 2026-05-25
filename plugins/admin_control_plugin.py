"""
AdminControlPlugin — controle total da IA pelo Discord (so owner/autorizados).

Comandos via "IA admin <subcomando>":

  INFORMACAO DE GUILDS
  IA admin guilds              — lista todos os servidores + IDs + membros
  IA admin guilds count        — quantos servidores o bot esta
  IA admin guilds info <id>    — detalhes de uma guild especifica

  CONVITES
  IA admin convite             — gera link OAuth2 do bot
  IA admin convite <guild_id>  — pega/cria invite de uma guild

  ENVIAR MENSAGEM REMOTA
  IA admin msg <guild_id> <channel_id> <texto>
  IA admin msg <guild_id> <texto>   — envia no 1o canal disponivel

  EMOTES VTUBE
  IA admin emote <nome>        — dispara emote no VTube Studio
  IA admin vtube status        — status do VTube Studio

  CONSOLE REMOTO
  IA admin cmd <comando>       — passthrough de comando interno da IA
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from plugins.base import BasePlugin, PluginContext

# PLUGIN_CLASS e necessario para o PluginManager auto-descobrir este plugin
PLUGIN_CLASS = None  # sera definido apos a classe


class AdminControlPlugin(BasePlugin):
    """Plugin de controle administrativo remoto via Discord."""

    name = "admin_control"

    def __init__(self, context: PluginContext) -> None:
        super().__init__(context)
        self.log = logging.getLogger("admin_control_plugin")
        self._discord: Any = None
        self._vtube: Any = None
        self._app: Any = None

    # -- Injecao de dependencias -----------------------------------------------

    def attach_discord(self, discord_service: Any) -> None:
        self._discord = discord_service

    def attach_vtube(self, vtube_service: Any) -> None:
        self._vtube = vtube_service

    def attach_app(self, app: Any) -> None:
        self._app = app

    # -- Ponto de entrada ------------------------------------------------------

    async def handle_admin_command(self, message: Any, raw_cmd: str) -> str:
        cmd = (raw_cmd or "").strip()
        lower = cmd.lower()

        if lower in {"guilds", "servidores", "servers"}:
            return await self._list_guilds()
        if lower in {"guilds count", "servidores count", "quantos servidores", "quantos servers"}:
            return await self._count_guilds()
        if lower.startswith("guilds info ") or lower.startswith("servidores info "):
            guild_id = cmd.split(" ", 2)[-1].strip()
            return await self._guild_info(guild_id)
        if lower in {"convite", "invite", "convidar"}:
            return await self._get_invite_link()
        if lower.startswith("convite ") or lower.startswith("invite "):
            guild_id = cmd.split(" ", 1)[1].strip()
            return await self._get_guild_invite(guild_id)
        if lower.startswith("msg ") or lower.startswith("mensagem "):
            parts_str = cmd.split(" ", 1)[1].strip()
            return await self._send_remote_message(parts_str)
        # IA admin link <nome_ou_id>  — invite do servidor indicado
        # IA admin link               — invite do servidor onde o comando foi digitado
        if lower == "link" or lower.startswith("link "):
            target = cmd[4:].strip() if lower.startswith("link ") else ""
            return await self._get_server_invite(message, target)

        if lower in {"vtube status", "vtube", "vtuber status"}:
            return self._vtube_status()
        if lower.startswith("emote "):
            emote_name = cmd.split(" ", 1)[1].strip()
            return await self._trigger_emote(emote_name)
        if lower.startswith("cmd "):
            console_cmd = cmd.split(" ", 1)[1].strip()
            return await self._run_console_command(console_cmd)
        if lower in {"help", "ajuda", "?", ""}:
            return self._help_text()

        return f"Comando admin desconhecido: `{cmd}`. Use `IA admin ajuda`."

    # -- Implementacoes --------------------------------------------------------

    async def _list_guilds(self) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        guilds = list(getattr(bot, "guilds", []) or [])
        if not guilds:
            return "O bot nao esta em nenhum servidor."
        lines = [f"**Bot em {len(guilds)} servidor(es):**"]
        for g in guilds:
            lines.append(
                f"- **{getattr(g, 'name', '?')}**"
                f" | ID: `{getattr(g, 'id', '?')}`"
                f" | {getattr(g, 'member_count', '?')} membros"
            )
        return "\n".join(lines)

    async def _count_guilds(self) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        count = len(list(getattr(bot, "guilds", []) or []))
        return f"O bot esta em **{count}** servidor(es)."

    async def _guild_info(self, guild_id: str) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        guild = self._find_guild(bot, guild_id)
        if guild is None:
            return f"Guild `{guild_id}` nao encontrada. Use `IA admin guilds`."
        owner = getattr(guild, "owner", None)
        owner_name = getattr(owner, "name", "?") if owner else "?"
        channels = list(getattr(guild, "text_channels", []) or [])
        ch_names = ", ".join(f"#{getattr(c, 'name', '?')}" for c in channels[:8])
        if len(channels) > 8:
            ch_names += f" (+{len(channels) - 8})"
        return (
            f"**{getattr(guild, 'name', '?')}** (ID: `{getattr(guild, 'id', '?')}`)\n"
            f"Dono: {owner_name} | Membros: {getattr(guild, 'member_count', '?')}\n"
            f"Canais de texto ({len(channels)}): {ch_names}"
        )

    async def _get_invite_link(self) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        user = getattr(bot, "user", None)
        bot_id = getattr(user, "id", None) if user else None
        if not bot_id:
            return "Nao consegui obter o ID do bot."
        permissions = 3214336
        url = (
            f"https://discord.com/api/oauth2/authorize"
            f"?client_id={bot_id}&permissions={permissions}&scope=bot"
        )
        return f"**Link de convite do bot:**\n{url}"

    async def _get_guild_invite(self, guild_id: str) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        guild = self._find_guild(bot, guild_id)
        if guild is None:
            return f"Guild `{guild_id}` nao encontrada. Use `IA admin guilds`."
        try:
            existing = await guild.invites()
            if existing:
                best = sorted(existing, key=lambda i: getattr(i, "max_uses", 0) or 0)[-1]
                url = getattr(best, "url", None)
                if url:
                    return f"Convite existente para **{getattr(guild, 'name', guild_id)}**: {url}"
        except Exception:
            pass
        channels = list(getattr(guild, "text_channels", []) or [])
        if not channels:
            return f"Sem canais de texto em **{getattr(guild, 'name', guild_id)}**."
        try:
            inv = await channels[0].create_invite(max_age=86400, max_uses=1, reason="Comando admin IA")
            return f"Convite criado (24h, 1 uso): {inv.url}"
        except Exception as exc:
            return f"Falha ao criar convite: {exc}"

    async def _send_remote_message(self, args: str) -> str:
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."
        parts = args.split(" ", 2)
        if not parts or not parts[0].strip():
            return (
                "Formato: `IA admin msg <guild_id> <channel_id> <texto>`\n"
                "ou: `IA admin msg <guild_id> <texto>`"
            )
        guild = self._find_guild(bot, parts[0].strip())
        if guild is None:
            return f"Guild `{parts[0]}` nao encontrada. Use `IA admin guilds`."
        channel = None
        texto = ""
        if len(parts) >= 3 and parts[1].strip().isdigit():
            channel = self._find_channel(guild, parts[1].strip())
            texto = parts[2].strip()
            if channel is None:
                return f"Canal `{parts[1]}` nao encontrado em **{getattr(guild, 'name', parts[0])}**."
        else:
            texto = " ".join(parts[1:]).strip()
            text_channels = list(getattr(guild, "text_channels", []) or [])
            if text_channels:
                channel = text_channels[0]
        if not texto:
            return "Texto da mensagem esta vazio."
        if channel is None:
            return f"Sem canal de texto em **{getattr(guild, 'name', parts[0])}**."
        try:
            await channel.send(texto[:1900])
            return (
                f"Mensagem enviada em **{getattr(guild, 'name', parts[0])}**"
                f" -> #{getattr(channel, 'name', '?')}."
            )
        except Exception as exc:
            return f"Falha ao enviar mensagem: {exc}"

    async def _get_server_invite(self, message: Any, target: str) -> str:
        """
        Gera ou busca invite de um servidor.
        - target vazio  → servidor onde o comando foi digitado
        - target string → busca pelo nome ou ID na lista de guilds do bot
        """
        bot = self._get_bot()
        if bot is None:
            return "Bot Discord nao esta pronto."

        # Determina qual guild usar
        if not target:
            # Servidor atual (onde o comando foi digitado)
            guild = getattr(message, "guild", None)
            if guild is None:
                return (
                    "Voce esta em DM. Use `IA admin link <nome_do_servidor>` "
                    "para pedir o link de um servidor especifico."
                )
        else:
            # Busca pelo nome ou ID entre os servidores que o bot conhece
            guild = self._find_guild(bot, target)
            if guild is None:
                guilds = list(getattr(bot, "guilds", []) or [])
                names = ", ".join(f"**{getattr(g, 'name', '?')}**" for g in guilds) or "nenhum"
                return (
                    f"Servidor `{target}` nao encontrado.\n"
                    f"Servidores disponiveis: {names}\n"
                    f"Use o nome exato ou o ID numerico."
                )

        guild_name = getattr(guild, "name", "?")

        # 1. Tenta reusar invite permanente/longa duracao existente
        invite_url = None
        try:
            existing = await guild.invites()
            if existing:
                # Prefere invite sem limite de uso e maior tempo restante
                best = sorted(
                    existing,
                    key=lambda i: (getattr(i, "max_uses", 1) or 999999, getattr(i, "max_age", 0) or 999999),
                    reverse=True,
                )[-1]
                invite_url = getattr(best, "url", None)
        except Exception:
            pass  # sem permissao para listar invites, tenta criar um novo

        # 2. Se nao achou, cria um novo no primeiro canal de texto disponivel
        if not invite_url:
            channels = list(getattr(guild, "text_channels", []) or [])
            if not channels:
                return f"Sem canais de texto em **{guild_name}** para gerar invite."
            try:
                inv = await channels[0].create_invite(
                    max_age=0,      # sem expiracao
                    max_uses=0,     # usos ilimitados
                    reason="Link solicitado via comando admin IA",
                )
                invite_url = inv.url
            except Exception as exc:
                return (
                    f"Sem permissao para criar invite em **{guild_name}**.\n"
                    f"Erro: {exc}\n"
                    f"Verifique se o bot tem a permissao 'Criar Link de Convite' nesse servidor."
                )

        if invite_url:
            return f"Link de convite para **{guild_name}**: {invite_url}"
        return f"Nao consegui gerar o link para **{guild_name}**. Verifique as permissoes do bot."

    def _vtube_status(self) -> str:
        vtube = self._vtube
        if vtube is None:
            return "VTube Studio nao configurado."
        connected = getattr(getattr(vtube, "state", None), "vtube_connected", False)
        ws = getattr(vtube, "websocket", None)
        token = bool(getattr(vtube, "token", None))
        cache = len(getattr(vtube, "_hotkey_cache", []))
        status = "Conectado" if (connected and ws) else "Desconectado"
        return (
            f"**VTube Studio**\n"
            f"Status: {status}\n"
            f"Token salvo: {'sim' if token else 'nao'}\n"
            f"Hotkeys em cache: {cache}"
        )

    async def _trigger_emote(self, emote_name: str) -> str:
        vtube = self._vtube
        if vtube is None:
            return "VTube Studio nao disponivel."
        if not getattr(getattr(vtube, "state", None), "vtube_connected", False):
            ok = await vtube.connect()
            if not ok:
                return "VTube Studio nao esta conectado. Abra o app e tente novamente."
        try:
            ok = await vtube.trigger_hotkey(emote_name)
            if ok:
                return f"Emote `{emote_name}` disparado no VTube Studio."
            return f"Hotkey `{emote_name}` nao encontrada no VTube Studio."
        except Exception as exc:
            return f"Erro ao disparar emote: {exc}"

    async def _run_console_command(self, console_cmd: str) -> str:
        app = self._app
        if app is None:
            return "Referencia a aplicacao nao disponivel."
        try:
            handler = getattr(app, "_handle_console_command", None)
            if handler is None:
                return "Metodo _handle_console_command nao encontrado na aplicacao."
            result = handler(console_cmd)
            if asyncio.iscoroutine(result):
                result = await result
            if result:
                return f"```\n{str(result)[:1500]}\n```"
            return f"Comando `{console_cmd}` executado (sem saida de texto)."
        except Exception as exc:
            return f"Erro ao executar `{console_cmd}`: {exc}"

    # -- Helpers ---------------------------------------------------------------

    def _get_bot(self) -> Any:
        return getattr(self._discord, "_bot", None) if self._discord else None

    def _find_guild(self, bot: Any, guild_id: str) -> Any:
        guild_id = str(guild_id).strip()
        for g in list(getattr(bot, "guilds", []) or []):
            if str(getattr(g, "id", "")) == guild_id:
                return g
        lower = guild_id.lower()
        for g in list(getattr(bot, "guilds", []) or []):
            if str(getattr(g, "name", "")).lower() == lower:
                return g
        return None

    def _find_channel(self, guild: Any, channel_id: str) -> Any:
        channel_id = str(channel_id).strip()
        for c in list(getattr(guild, "text_channels", []) or []):
            if str(getattr(c, "id", "")) == channel_id:
                return c
        return None

    def _help_text(self) -> str:
        return (
            "**Comandos Admin (so owner/autorizados):**\n"
            "```\n"
            "IA admin guilds               - lista servidores\n"
            "IA admin guilds count         - quantos servidores\n"
            "IA admin guilds info <id>     - detalhes de uma guild\n"
            "IA admin convite              - link OAuth2 do bot\n"
            "IA admin convite <guild_id>   - invite de uma guild\n"
            "IA admin msg <guild> <canal> <texto>\n"
            "IA admin msg <guild> <texto>\n"
            "IA admin link                 - invite deste servidor\n"
            "IA admin link <nome_ou_id>    - invite de outro servidor\n"
            "IA admin vtube status         - status VTube Studio\n"
            "IA admin emote <nome>         - dispara emote\n"
            "IA admin cmd <comando>        - console remoto\n"
            "```"
        )


PLUGIN_CLASS = AdminControlPlugin
