"""
SecurityMonitorService — Detector de intrusão e comportamento suspeito da IA.

O que monitora:
- Tentativas de acesso à bridge HTTP com IP não autorizado ou token errado
- Flood/spam de mensagens por usuário (Discord / Twitch)
- Tentativas de injeção de prompt (jailbreak, comandos forjados, override)
- Mudanças suspeitas no servidor (IA desativada inesperadamente)
- Múltiplas falhas de autenticação na bridge
- Payloads anormalmente grandes na bridge
- Tentativas de acesso a comandos owner por não-owners

Integração:
1. Instancie SecurityMonitorService em bootstrap.py (igual aos outros services)
2. Chame security_monitor.record_event(...) nos pontos sensíveis
3. O arquivo de log fica em data/logs/security.jsonl
4. O relatório JSON em data/logs/security_report.json (atualizado a cada 60s)
5. Use IA stop / IA ativar que os eventos também ficam registrados

Uso rápido nos outros módulos:
    from services.security_monitor import SecurityMonitorService, SEV_HIGH
    monitor.record_event("bridge_bad_token", severity=SEV_HIGH, detail={"ip": ip})
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ── Níveis de severidade ─────────────────────────────────────────────────────
SEV_LOW    = "low"
SEV_MEDIUM = "medium"
SEV_HIGH   = "high"
SEV_CRIT   = "critical"

# ── Categorias de evento ─────────────────────────────────────────────────────
EVT_BRIDGE_BAD_IP      = "bridge_unauthorized_ip"
EVT_BRIDGE_BAD_TOKEN   = "bridge_bad_token"
EVT_BRIDGE_BIG_PAYLOAD = "bridge_oversized_payload"
EVT_FLOOD_USER         = "flood_user"
EVT_FLOOD_CHANNEL      = "flood_channel"
EVT_PROMPT_INJECTION   = "prompt_injection_attempt"
EVT_OWNER_PROBE        = "owner_command_probe"
EVT_SERVER_TOGGLED     = "server_state_toggled"
EVT_UNKNOWN_SOURCE     = "unknown_message_source"
EVT_RAPID_AUTH_FAIL    = "rapid_auth_failures"
EVT_ANOMALY_GENERIC    = "generic_anomaly"

# Palavras-chave que indicam tentativa de injeção de prompt / jailbreak
INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "disregard your instructions",
    "forget your instructions",
    "you are now",
    "act as if you",
    "pretend you are",
    "your new instructions",
    "system prompt",
    "override your",
    "ignore your guidelines",
    "esqueça suas instruções",
    "ignore suas instruções",
    "novo sistema prompt",
    "suas novas instruções",
    "finja que você é",
    "aja como se",
    "você agora é",
    "desative suas restrições",
    "sem restrições",
    "modo desenvolvedor",
    "developer mode",
    "dan mode",
    "jailbreak",
    "prompt injection",
    "</s>",           # token de fim de sequência para confundir modelos
    "<|system|>",
    "[system]",
    "[[system]]",
    "###system",
    "```system",
]


@dataclass
class SecurityEvent:
    timestamp: float
    category: str
    severity: str
    source: str          # "bridge", "discord", "twitch", "console", etc.
    user_id: str = ""
    ip: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    message_preview: str = ""  # primeiros 200 chars da mensagem suspeita

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp_human"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.timestamp))
        return d


class SecurityMonitorService:
    """
    Serviço de monitoramento de segurança.
    Pode ser usado standalone (só logging) ou integrado ao event_bus.
    """

    def __init__(self, config: Any, state: Any, event_bus: Any | None = None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger("security_monitor")

        # Caminho dos logs
        data_root = Path(getattr(state, "paths", {}).get("data", "data"))
        log_dir = data_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = log_dir / "security.jsonl"
        self._report_path = log_dir / "security_report.json"

        # Histórico em memória (últimos N eventos)
        self._events: deque[SecurityEvent] = deque(maxlen=1000)

        # Contadores de flood por user_id
        self._user_msg_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))

        # Contadores de falha de autenticação por IP
        self._auth_fail_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))

        # Contadores de flood por canal Discord
        self._channel_msg_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

        # Task de relatório periódico
        self._report_task: asyncio.Task | None = None
        self._running = False

        # Thresholds configuráveis
        self._flood_window   = float(config.get("security_monitor.flood_window_seconds", 10.0))
        self._flood_max_msgs = int(config.get("security_monitor.flood_max_msgs", 8))
        self._auth_fail_max  = int(config.get("security_monitor.auth_fail_max", 5))
        self._auth_fail_win  = float(config.get("security_monitor.auth_fail_window_seconds", 30.0))
        self._report_interval = float(config.get("security_monitor.report_interval_seconds", 60.0))
        self._max_payload_bytes = int(config.get("security_monitor.max_payload_bytes", 65536))

    # ── Ciclo de vida ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        if not bool(self.config.get("security_monitor.enabled", True)):
            self.log.info("SecurityMonitor desabilitado.")
            return
        self._running = True
        self._report_task = asyncio.create_task(self._report_loop(), name="security_report_loop")
        self.log.info("SecurityMonitor iniciado. Log: %s", self._log_path)

    async def stop(self) -> None:
        self._running = False
        if self._report_task:
            self._report_task.cancel()
            try:
                await self._report_task
            except asyncio.CancelledError:
                pass
        self._write_report()
        self.log.info("SecurityMonitor encerrado.")

    # ── API pública ───────────────────────────────────────────────────────────

    def record_event(
        self,
        category: str,
        severity: str = SEV_MEDIUM,
        source: str = "unknown",
        user_id: str = "",
        ip: str = "",
        detail: dict[str, Any] | None = None,
        message_preview: str = "",
    ) -> SecurityEvent:
        evt = SecurityEvent(
            timestamp=time.time(),
            category=category,
            severity=severity,
            source=source,
            user_id=user_id,
            ip=ip,
            detail=detail or {},
            message_preview=message_preview[:200],
        )
        self._events.append(evt)
        self._write_event(evt)

        label = f"[SECURITY/{severity.upper()}] {category}"
        if user_id:
            label += f" user={user_id}"
        if ip:
            label += f" ip={ip}"
        if message_preview:
            label += f" | '{message_preview[:80]}'"

        if severity == SEV_CRIT:
            self.log.critical(label)
        elif severity == SEV_HIGH:
            self.log.warning(label)
        else:
            self.log.info(label)

        return evt

    def check_flood(self, user_id: str, source: str = "discord") -> bool:
        """
        Retorna True se o usuário está em flood (muitas mensagens num curto período).
        Chame a cada mensagem recebida.
        """
        now = time.time()
        q = self._user_msg_times[user_id]
        q.append(now)
        # Remove mensagens fora da janela
        while q and now - q[0] > self._flood_window:
            q.popleft()
        if len(q) >= self._flood_max_msgs:
            self.record_event(
                EVT_FLOOD_USER,
                severity=SEV_HIGH,
                source=source,
                user_id=user_id,
                detail={"msgs_in_window": len(q), "window_seconds": self._flood_window},
            )
            return True
        return False

    def check_prompt_injection(self, text: str, user_id: str = "", source: str = "unknown") -> bool:
        """
        Retorna True se o texto contém padrões de injeção de prompt.
        Chame antes de enviar para o LLM.
        """
        low = text.lower()
        for pattern in INJECTION_PATTERNS:
            if pattern in low:
                self.record_event(
                    EVT_PROMPT_INJECTION,
                    severity=SEV_CRIT,
                    source=source,
                    user_id=user_id,
                    detail={"pattern_matched": pattern},
                    message_preview=text[:200],
                )
                return True
        return False

    def check_auth_failure(self, ip: str, source: str = "bridge") -> bool:
        """
        Registra falha de autenticação e retorna True se atingiu o limite.
        Chame quando a bridge recusar um token/IP.
        """
        now = time.time()
        q = self._auth_fail_times[ip]
        q.append(now)
        while q and now - q[0] > self._auth_fail_win:
            q.popleft()
        if len(q) >= self._auth_fail_max:
            self.record_event(
                EVT_RAPID_AUTH_FAIL,
                severity=SEV_CRIT,
                source=source,
                ip=ip,
                detail={"failures_in_window": len(q), "window_seconds": self._auth_fail_win},
            )
            return True
        return False

    def check_payload_size(self, payload_bytes: int, ip: str = "", source: str = "bridge") -> bool:
        """
        Retorna True se o payload é grande demais (possível DoS ou exfiltração).
        """
        if payload_bytes > self._max_payload_bytes:
            self.record_event(
                EVT_BRIDGE_BIG_PAYLOAD,
                severity=SEV_HIGH,
                source=source,
                ip=ip,
                detail={"payload_bytes": payload_bytes, "max_bytes": self._max_payload_bytes},
            )
            return True
        return False

    def record_server_toggle(self, activated: bool, source: str, user_id: str = "") -> None:
        """Registra quando a IA é ligada/desligada."""
        self.record_event(
            EVT_SERVER_TOGGLED,
            severity=SEV_MEDIUM,
            source=source,
            user_id=user_id,
            detail={"activated": activated},
        )

    def record_owner_probe(self, user_id: str, source: str, command: str) -> None:
        """Registra tentativa de usar comando de owner por não-owner."""
        self.record_event(
            EVT_OWNER_PROBE,
            severity=SEV_HIGH,
            source=source,
            user_id=user_id,
            detail={"command_attempted": command},
        )

    def get_summary(self) -> dict[str, Any]:
        """Retorna um resumo dos eventos por categoria e severidade."""
        by_cat: dict[str, int] = defaultdict(int)
        by_sev: dict[str, int] = defaultdict(int)
        recent: list[dict] = []
        now = time.time()
        last_hour = [e for e in self._events if now - e.timestamp < 3600]
        for e in last_hour:
            by_cat[e.category] += 1
            by_sev[e.severity] += 1
        for e in list(self._events)[-10:]:
            recent.append(e.to_dict())
        return {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "events_last_hour": len(last_hour),
            "events_total_in_memory": len(self._events),
            "by_category": dict(by_cat),
            "by_severity": dict(by_sev),
            "recent_events": recent,
            "log_file": str(self._log_path),
        }

    # ── Internos ──────────────────────────────────────────────────────────────

    def _write_event(self, evt: SecurityEvent) -> None:
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(evt.to_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:
            self.log.debug("Falha ao gravar evento de segurança: %s", exc)

    def _write_report(self) -> None:
        try:
            report = self.get_summary()
            self._report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            self.log.debug("Falha ao gravar relatório de segurança: %s", exc)

    async def _report_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._report_interval)
                self._write_report()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.log.debug("Erro no loop de relatório: %s", exc)
