from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests

from constants import EVENT_LLM_TEXT_DONE, EVENT_LLM_TEXT_START
from modules.persona_runtime import PersonaRuntime
from modules.behavior_governor import BehaviorGovernor


class LLMText:
    def __init__(self, config, state, custom_prompt, injections, plugin_manager, memory, event_bus) -> None:
        self.config = config
        self.state = state
        self.custom_prompt = custom_prompt
        self.injections = injections
        self.plugin_manager = plugin_manager
        self.memory = memory
        self.event_bus = event_bus

        base_url = config.env(
            config.get("llm_text.api_base_env", "OLLAMA_BASE_URL"),
            config.get("llm.endpoint", "http://127.0.0.1:11434/api"),
        )
        self.base_url = (base_url or "http://127.0.0.1:11434/api").rstrip("/")
        if self.base_url.endswith("/api"):
            self.base_url = self.base_url[:-4]

        self.model = config.get("llm_text.model", config.get("llm.model", "nemotron-3-super:cloud"))
        self.request_timeout = float(config.get("llm_text.request_timeout_seconds", 120.0))
        self.low_latency_request_timeout = float(config_get(config, "llm_text.low_latency_request_timeout_seconds", 16.0))
        self.normal_request_timeout = float(config_get(config, "llm_text.normal_request_timeout_seconds", 38.0))
        self.empty_retry_timeout = float(config_get(config, "llm_text.empty_retry_timeout_seconds", 8.0))
        self.phase_logging = bool(config_get(config, "llm_text.log_phase_timing", False))
        self.log = logging.getLogger("llm_text")
        self.api_key_env = config.get("llm_text.api_key_env", config.get("llm.api_key_env", "OLLAMA_API_KEY"))
        self.api_key = (config.env(self.api_key_env, "") or "").strip()
        self.disable_thinking = bool(config_get(config, "llm_text.disable_thinking", True))
        self.force_direct_final_answer = bool(config_get(config, "llm_text.force_direct_final_answer", True))
        root_path = Path(__file__).resolve().parents[1]
        self.persona_runtime = PersonaRuntime(config, root_path=root_path)
        self.behavior_governor = BehaviorGovernor(config, state)

    async def generate(
        self,
        user_text: str,
        route: str = "text",
        extra_context: Dict[str, Any] | None = None,
        images: List[str] | None = None,
        model: str | None = None,
        base_url: str | None = None,
        context_size: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        phase_started_at = started_at

        def _phase(name: str) -> None:
            nonlocal phase_started_at
            if not self.phase_logging:
                phase_started_at = loop.time()
                return
            now = loop.time()
            try:
                self.log.info("fase_llm_text=%s duracao_ms=%.0f low_latency=%s rota=%s", name, (now - phase_started_at) * 1000.0, low_latency, route)
            except Exception:
                pass
            phase_started_at = now

        await self.event_bus.publish(EVENT_LLM_TEXT_START, {"text": user_text, "route": route})

        extra_context = extra_context or {}
        low_latency = bool(extra_context.get("low_latency", False))
        token_budget_mode = self._classify_token_budget_mode(user_text, extra_context, low_latency=low_latency)
        extra_context["token_budget_mode"] = token_budget_mode
        if bool(config_get(self.config, "adaptive_response.enabled", True)) and not extra_context.get("adaptive_response_hint"):
            extra_context["adaptive_response_hint"] = self.behavior_governor.adaptive_hint(user_text, token_budget_mode, route=route)
        memory_mode = str(extra_context.get("memory_mode") or getattr(self.state, "memory_mode", "expanded") or "expanded").lower()
        if low_latency or token_budget_mode in {"simple", "compact"}:
            memory_mode = "compact"
        elif token_budget_mode == "deep":
            memory_mode = "deep"
        memory_query = self._build_memory_query(user_text, memory_mode=memory_mode)
        skip_memory = (low_latency and bool(config_get(self.config, "orchestrator.low_latency_skip_memory", True))) or (token_budget_mode == "simple" and bool(config_get(self.config, "token_budget.simple_skip_memory", False)))
        if skip_memory:
            memory_items = []
        else:
            try:
                memory_items = await asyncio.wait_for(
                    self.memory.recall(memory_query),
                    timeout=float(config_get(self.config, "orchestrator.low_latency_memory_timeout_seconds" if low_latency else "orchestrator.memory_timeout_seconds", 0.35 if low_latency else 3.0)),
                )
            except Exception:
                memory_items = []
        _phase("memory_recall")
        memory_items = self._apply_memory_mode(memory_items, memory_mode)
        preserve_special = bool(config_get(self.config, 'token_budget.preserve_special_modules', True))
        skip_plugins = ((low_latency and bool(config_get(self.config, "orchestrator.low_latency_skip_plugins", False))) or (token_budget_mode == "simple" and bool(config_get(self.config, "token_budget.simple_skip_plugins", True)))) and not preserve_special
        if skip_plugins:
            plugin_context = ""
        else:
            try:
                plugin_context = await asyncio.wait_for(
                    self.plugin_manager.build_runtime_context(user_text),
                    timeout=float(config_get(self.config, "orchestrator.low_latency_plugin_timeout_seconds" if low_latency else "orchestrator.plugin_timeout_seconds", 0.45 if low_latency else 3.0)),
                )
            except Exception:
                plugin_context = ""
        _phase("plugin_context")
        self._apply_injection_policy(user_text)
        dynamic_persona = self.persona_runtime.build_dynamic_block(user_text, extra_context=extra_context)
        rendered_injections = self.injections.render()
        if dynamic_persona:
            rendered_injections = (rendered_injections + "\n\n" + dynamic_persona).strip()
        injections = self._trim_text_for_budget(rendered_injections, "injections", token_budget_mode)
        anti_thinking_instruction = (
            "\n[REGRA TÉCNICA OBRIGATÓRIA — MÁXIMA PRIORIDADE]\n"
            "Responda SOMENTE com a fala final da Ai, diretamente, sem qualquer prefácio.\n"
            "PROIBIDO: <think>, </think>, [think], [/think], <thinking>, reasoning, chain-of-thought, "
            "análise interna, plano, rascunho, 'vou responder', 'deixa eu pensar', notas ou etiquetas de qualquer tipo.\n"
            "NÃO escreva nada antes da resposta. A primeira palavra já deve ser a fala da Ai.\n"
            "Para entradas simples como 'oi', 'tudo bem', 'ok', responda em UMA frase curta e natural.\n"
        ) if self.force_direct_final_answer else ""
        system_prompt = self.custom_prompt.build_system_prompt(
            memory_items=memory_items,
            runtime_context=plugin_context,
            extra_context=extra_context,
        )

        user_message: Dict[str, Any] = {"role": "user", "content": user_text}
        if images:
            user_message["images"] = images

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt + anti_thinking_instruction},
            {"role": "system", "content": injections},
        ]
        recent_override = None
        if low_latency:
            recent_override = int(config_get(self.config, 'orchestrator.low_latency_recent_turns', 2))
        elif token_budget_mode == "simple":
            recent_override = int(config_get(self.config, 'token_budget.simple_recent_turns', 1))
        elif token_budget_mode == "compact":
            recent_override = int(config_get(self.config, 'token_budget.compact_recent_turns', 3))
        messages.extend(self._build_recent_chat_messages(max_turns_override=recent_override))
        messages = self._trim_messages_for_budget(messages, token_budget_mode)
        messages.append(user_message)

        # Garante que think:false seja sempre enviado para modelos que suportam (Ollama >=0.5)
        # Mesmo que disable_thinking=false, enviamos think:false para modelos que gastam tokens em <thinking>
        _disable_think = bool(self.disable_thinking) or bool(config_get(self.config, 'llm_text.force_no_think', True))
        payload = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            # Modelos como nemotron/gpt-oss podem gastar todo o num_predict em `thinking` e devolver content vazio.
            # O campo `think: false` é aceito por versões recentes do Ollama; versões antigas ignoram sem quebrar.
            "think": False if _disable_think else None,
            "options": {
                "num_ctx": int(context_size or config_get(self.config, "llm_text.context_size", self.config.get("llm.context_size", 8192))),
                "temperature": float(temperature if temperature is not None else config_get(self.config, "llm_text.temperature", self.config.get("llm.generation.temperature", 0.78))),
                "min_p": float(config_get(self.config, "llm_text.min_p", self.config.get("llm.generation.min_p", 0.06))),
                "top_p": float(config_get(self.config, "llm_text.top_p", self.config.get("llm.generation.top_p", 0.88))),
                "top_k": int(config_get(self.config, "llm_text.top_k", self.config.get("llm.generation.top_k", 60))),
                "repeat_penalty": float(config_get(self.config, "llm_text.repeat_penalty", self.config.get("llm.generation.repeat_penalty", 1.12))),
                "repeat_last_n": int(config_get(self.config, "llm_text.repeat_last_n", self.config.get("llm.generation.repeat_last_n", 2048))),
                "frequency_penalty": float(config_get(self.config, "llm_text.frequency_penalty", self.config.get("llm.generation.frequency_penalty", 0.03))),
                "presence_penalty": float(config_get(self.config, "llm_text.presence_penalty", self.config.get("llm.generation.presence_penalty", 0.02))),
                # max_tokens adaptativo: economiza tokens em conversa casual e libera profundidade quando necessário.
                "num_predict": int(max_tokens or self.behavior_governor.target_max_tokens(token_budget_mode, user_text, route=route, current=int(config_get(self.config, "llm_text.max_tokens", 500)))),
                "stop": self.config.get("llm_text.stop_strings", self.config.get("llm.stop_strings", [])) or [],
            },
        }
        banned_tokens = str(config_get(self.config, "llm_text.banned_tokens", self.config.get("llm.banned_tokens", "")) or "").strip()
        if banned_tokens:
            payload["options"]["banned_tokens"] = banned_tokens
        payload = {key: value for key, value in payload.items() if value is not None}
        _phase("prompt_build")

        self._write_debug_payload(
            payload=payload,
            memory_query=memory_query,
            memory_items=memory_items,
            plugin_context=plugin_context,
            injections=injections,
            extra_context=extra_context,
        )

        request_base_url = (base_url or self.base_url).rstrip("/")
        if request_base_url.endswith("/api"):
            request_base_url = request_base_url[:-4]

        effective_timeout = self._effective_request_timeout(low_latency=low_latency, retry=False)
        try:
            response = await asyncio.to_thread(
                requests.post,
                f"{request_base_url}/api/chat",
                json=payload,
                headers=self._headers(),
                timeout=effective_timeout,
            )
            response.raise_for_status()
        finally:
            _phase("llm_http")

        raw = response.json()
        self._record_llm_usage(raw, route=route, model_name=str(model or self.model), retried=False)
        text = self._extract_text_from_chat_response(raw)

        # Alguns endpoints compatíveis com Ollama retornam 200 com conteúdo vazio em aquecimento/timeout parcial.
        # Também ocorre quando done_reason='length': o modelo gastou todos os tokens em <thinking> e
        # não sobrou espaço para message.content. Nesses casos forçamos retry com contexto menor.
        _done_reason = str((raw.get("done_reason") or raw.get("finish_reason") or "")).lower()
        _truncated_by_length = (_done_reason == "length") and not text
        if (not text or _truncated_by_length) and bool(config_get(self.config, "llm_text.retry_empty_response", True)):
            retry_payload = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
            retry_payload["think"] = False
            # Se o modelo truncou por length, reduzimos o histórico de turns no retry para liberar
            # espaço no contexto e garantir que a resposta caiba no num_predict.
            if _truncated_by_length:
                retry_msgs = [m for m in retry_payload.get("messages", []) if m.get("role") == "system"]
                # Mantém apenas os 2 últimos turns de usuário/assistente + a mensagem atual
                non_system = [m for m in retry_payload.get("messages", []) if m.get("role") != "system"]
                retry_payload["messages"] = retry_msgs + non_system[-3:]
            retry_payload["options"]["num_predict"] = 180  # valor fixo conservador para garantir resposta
            retry_payload["options"]["temperature"] = min(float(retry_payload["options"].get("temperature", 0.7)), 0.55)
            retry_payload["messages"].append({
                "role": "system",
                "content": "Responda agora com SOMENTE a fala final da Ai, em português, sem thinking/análise. Uma frase curta se a entrada for simples."
            })
            retry_timeout = self._effective_request_timeout(low_latency=low_latency, retry=True)
            try:
                retry_response = await asyncio.to_thread(
                    requests.post,
                    f"{request_base_url}/api/chat",
                    json=retry_payload,
                    headers=self._headers(),
                    timeout=retry_timeout,
                )
                retry_response.raise_for_status()
            finally:
                _phase("llm_empty_retry_http")
            retry_raw = retry_response.json()
            self._record_llm_usage(retry_raw, route=route, model_name=str(model or self.model), retried=True)
            retry_text = self._extract_text_from_chat_response(retry_raw)
            if retry_text:
                raw = retry_raw
                text = retry_text

        if bool(config_get(self.config, "behavior.enabled", True)):
            decision = self.behavior_governor.moderate(text, user_text=user_text, mode=token_budget_mode, route=route)
            text = decision.text
            try:
                raw.setdefault("behavior_governor", {"changed": decision.changed, "reason": decision.reason, "mode": decision.mode})
            except Exception:
                pass

        result = {
            "text": text,
            "memory_query": memory_query,
            "memory_items": memory_items,
            "plugin_context": plugin_context,
            "raw": raw,
        }

        try:
            latency_ms = (asyncio.get_running_loop().time() - started_at) * 1000.0
            result["latency_ms"] = latency_ms
            setattr(self.state, "last_llm_latency_ms", latency_ms)
        except Exception:
            pass
        await self.event_bus.publish(EVENT_LLM_TEXT_DONE, result)
        return result


    def _effective_request_timeout(self, *, low_latency: bool, retry: bool = False) -> float:
        """Mantém o timeout HTTP menor que o timeout do turno.

        Importante: asyncio.wait_for cancela a coroutine, mas requests.post dentro de
        asyncio.to_thread pode continuar ocupando o endpoint até o timeout do próprio
        requests. Por isso o timeout HTTP precisa ser curto, principalmente no STT.
        """
        base = self.low_latency_request_timeout if low_latency else self.normal_request_timeout
        if retry:
            base = min(base, self.empty_retry_timeout)
        return max(1.0, min(float(self.request_timeout), float(base)))

    def _classify_token_budget_mode(self, user_text: str, extra_context: Dict[str, Any], *, low_latency: bool = False) -> str:
        """Escolhe quanto contexto mandar ao LLM sem deixar a IA burra.

        simple: saudação/ack curta, sem precisar plugins/memória pesada.
        compact: pergunta curta normal.
        normal: padrão equilibrado.
        deep: código, diagnóstico, arquivos, Discord, logs e tarefas longas.
        """
        if not bool(config_get(self.config, "token_budget.enabled", True)):
            return "normal"
        if low_latency:
            return "compact"
        text = " ".join((user_text or "").lower().split())
        if extra_context.get("route") in {"code", "repair", "diagnostic"}:
            return "deep"
        deep_terms = (
            "codigo", "código", "erro", "log", "stack", "traceback", "discord", "zip", "rar",
            "arquivo", "corrigir", "patch", "projeto", "função", "funcao", "classe", "token",
            "latência", "latencia", "llm", "ollama", "diagnostico", "diagnóstico", "debug",
        )
        if any(term in text for term in deep_terms) or len(text) > int(config_get(self.config, "token_budget.deep_min_chars", 420)):
            return "deep"
        simple_exact = {"oi", "ola", "olá", "e ai", "e aí", "ok", "sim", "nao", "não", "hm", "aham", "ta", "tá", "teste", "testando"}
        if text in simple_exact or (len(text) <= int(config_get(self.config, "token_budget.simple_max_chars", 24)) and len(text.split()) <= 4):
            return "simple"
        if len(text) <= int(config_get(self.config, "token_budget.compact_max_chars", 160)):
            return "compact"
        return "normal"

    def _char_budget(self, section: str, mode: str) -> int:
        key = f"token_budget.{mode}.{section}_max_chars"
        defaults = {
            ("simple", "system"): 3600, ("simple", "injections"): 900, ("simple", "message"): 500,
            ("compact", "system"): 5200, ("compact", "injections"): 1400, ("compact", "message"): 900,
            ("normal", "system"): 7800, ("normal", "injections"): 2400, ("normal", "message"): 1400,
            ("deep", "system"): 12000, ("deep", "injections"): 4200, ("deep", "message"): 2600,
        }
        return int(config_get(self.config, key, defaults.get((mode, section), 2000)))

    def _trim_text_for_budget(self, text: str, section: str, mode: str) -> str:
        text = str(text or "").strip()
        limit = self._char_budget(section, mode)
        if limit <= 0 or len(text) <= limit:
            return text
        return text[: max(0, limit - 120)].rstrip() + "\n[...contexto reduzido para economizar tokens...]"

    def _trim_messages_for_budget(self, messages: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
        trimmed: List[Dict[str, Any]] = []
        for msg in messages:
            item = dict(msg)
            role = str(item.get("role") or "")
            if role == "system":
                section = "system" if not trimmed else "injections"
            else:
                section = "message"
            content = item.get("content")
            if isinstance(content, str):
                item["content"] = self._trim_text_for_budget(content, section, mode)
            trimmed.append(item)
        return trimmed

    def _build_recent_chat_messages(self, max_turns_override: int | None = None) -> List[Dict[str, Any]]:
        max_turns = int(max_turns_override if max_turns_override is not None else config_get(self.config, "llm_text.recent_turns", 6))
        turns = list(getattr(self.state, "recent_turns", []) or [])[-max_turns:]
        messages: List[Dict[str, Any]] = []
        for turn in turns:
            user = str(turn.get("user", "") or "").strip()
            assistant = str(turn.get("assistant", "") or "").strip()
            if user:
                messages.append({"role": "user", "content": user})
            if assistant:
                messages.append({"role": "assistant", "content": assistant})
        return messages[-(max_turns * 2):]

    def _build_memory_query(self, user_text: str, memory_mode: str = "expanded") -> str:
        recent = []
        recent_limit = {"compact": 2, "expanded": 4, "deep": 8}.get(memory_mode, 4)
        max_chars = {"compact": 900, "expanded": 1800, "deep": 3200}.get(memory_mode, 1800)
        for turn in list(getattr(self.state, "recent_turns", []) or [])[-recent_limit:]:
            user = str(turn.get("user", "") or "").strip()
            assistant = str(turn.get("assistant", "") or "").strip()
            if user:
                recent.append(f"host: {user}")
            if assistant:
                recent.append(f"Ai: {assistant}")
        recent.append(f"host: {user_text}")
        return "\n".join(recent)[-max_chars:]

    def _apply_memory_mode(self, memory_items: List[Dict[str, Any]], memory_mode: str) -> List[Dict[str, Any]]:
        limits = {
            "compact": int(config_get(self.config, "memory.compact_prompt_items", 3)),
            "expanded": int(config_get(self.config, "memory.max_prompt_items", 6)),
            "deep": int(config_get(self.config, "memory.deep_prompt_items", 10)),
        }
        limit = max(1, limits.get(memory_mode, limits["expanded"]))
        return list(memory_items or [])[:limit]

    def _write_debug_payload(
        self,
        payload: Dict[str, Any],
        memory_query: str,
        memory_items: List[Dict[str, Any]],
        plugin_context: Dict[str, Any],
        injections: str,
        extra_context: Dict[str, Any],
    ) -> None:
        enabled = bool(config_get(self.config, "llm_text.debug_payload", self.config.get("app.debug", False)))
        if not enabled:
            return
        try:
            debug_dir = Path(getattr(self.state, "paths", {}).get("root", Path.cwd())) / "data" / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            safe_payload = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
            for message in safe_payload.get("messages", []):
                if isinstance(message, dict) and message.get("images"):
                    message["images"] = [f"<base64_image:{len(str(img))} chars>" for img in message.get("images", [])]
            debug = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "memory_query": memory_query,
                "memory_items": memory_items,
                "plugin_context": plugin_context,
                "injections": injections,
                "extra_context": extra_context,
                "payload": safe_payload,
            }
            (debug_dir / "last_llm_payload.json").write_text(json.dumps(debug, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        except Exception:
            # Debug nunca deve quebrar a conversa.
            return


    def _extract_text_from_chat_response(self, raw: Dict[str, Any]) -> str:
        """Extrai apenas a resposta final.

        Alguns modelos/proxies compatíveis com Ollama retornam campos separados como
        message.thinking/reasoning e deixam message.content vazio quando `num_predict`
        acaba. Esses campos NÃO devem virar resposta da Ai; servem só para diagnóstico.
        """
        if not isinstance(raw, dict):
            return ""

        def clean_final_text(value: Any) -> str:
            if not isinstance(value, str):
                return ""
            text = value.strip()
            if not text:
                return ""
            # Remove blocos de raciocínio caso algum modelo coloque <think> dentro do content.
            text = re.sub(r"(?is)<think>.*?</think>", "", text).strip()
            text = re.sub(r"(?is)<thinking>.*?</thinking>", "", text).strip()
            # Remove variantes com colchetes: [think]...[/think]
            text = re.sub(r"(?is)\[think\].*?\[/think\]", "", text).strip()
            # Remove blocos de thinking truncados (sem fechamento) — quando done_reason=length
            # o modelo para no meio do <think> e não fecha a tag
            text = re.sub(r"(?is)<think>.*$", "", text).strip()
            text = re.sub(r"(?is)\[think\].*$", "", text).strip()
            # Remove prefixos comuns de modelos que vazam separadores.
            text = re.sub(r"(?i)^\s*(final answer|resposta final|assistant|ai)\s*[:：-]\s*", "", text).strip()
            # Remove "We need to respond as..." e outros vazamentos de raciocínio interno em inglês
            if re.match(r"(?i)^(we need|i need|let me|okay,|first,|so,|the user|erick|now,)\b", text):
                # Provavelmente é raciocínio interno vazado — retorna vazio para forçar retry
                return ""
            return text

        message = raw.get("message") or {}
        if isinstance(message, dict):
            content = message.get("content")
            text = clean_final_text(content)
            if text:
                return text
            # Compatibilidade com proxies que retornam lista de blocos.
            if isinstance(content, list):
                parts: List[str] = []
                for block in content:
                    if isinstance(block, str):
                        parts.append(block)
                    elif isinstance(block, dict):
                        # Ignora blocos explicitamente marcados como raciocínio.
                        kind = str(block.get("type") or block.get("role") or "").lower()
                        if kind in {"thinking", "reasoning", "analysis"}:
                            continue
                        parts.append(str(block.get("text") or block.get("content") or ""))
                joined = clean_final_text("".join(parts))
                if joined:
                    return joined
            # Não usar message.thinking/reasoning como fala; isso é pensamento interno.

        for key in ("response", "content", "text", "output"):
            text = clean_final_text(raw.get(key))
            if text:
                return text
        return ""


    def _record_llm_usage(self, raw: Dict[str, Any], *, route: str, model_name: str, retried: bool = False) -> None:
        """Guarda métricas acumuladas de requests/tokens do Ollama no state.

        Ollama normalmente retorna prompt_eval_count e eval_count em cada /api/chat.
        - prompt_eval_count = tokens de entrada/prompt avaliados
        - eval_count = tokens gerados na resposta
        - total = soma aproximada usada naquela chamada
        """
        try:
            prompt_tokens = int(raw.get("prompt_eval_count") or 0)
            completion_tokens = int(raw.get("eval_count") or 0)
            total_tokens = prompt_tokens + completion_tokens
            stats = getattr(self.state, "llm_usage_stats", None)
            if not isinstance(stats, dict):
                stats = {
                    "requests_total": 0,
                    "retry_requests_total": 0,
                    "prompt_tokens_total": 0,
                    "completion_tokens_total": 0,
                    "tokens_total": 0,
                    "last": {},
                    "by_route": {},
                }
            stats["requests_total"] = int(stats.get("requests_total") or 0) + 1
            if retried:
                stats["retry_requests_total"] = int(stats.get("retry_requests_total") or 0) + 1
            stats["prompt_tokens_total"] = int(stats.get("prompt_tokens_total") or 0) + prompt_tokens
            stats["completion_tokens_total"] = int(stats.get("completion_tokens_total") or 0) + completion_tokens
            stats["tokens_total"] = int(stats.get("tokens_total") or 0) + total_tokens
            by_route = stats.setdefault("by_route", {})
            item = by_route.setdefault(str(route or "text"), {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "tokens": 0})
            item["requests"] = int(item.get("requests") or 0) + 1
            item["prompt_tokens"] = int(item.get("prompt_tokens") or 0) + prompt_tokens
            item["completion_tokens"] = int(item.get("completion_tokens") or 0) + completion_tokens
            item["tokens"] = int(item.get("tokens") or 0) + total_tokens
            stats["last"] = {
                "route": str(route or "text"),
                "model": str(raw.get("model") or model_name or ""),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokens": total_tokens,
                "done_reason": str(raw.get("done_reason") or raw.get("finish_reason") or ""),
                "retried": bool(retried),
                "total_duration_ms": round(float(raw.get("total_duration") or 0) / 1_000_000, 2) if raw.get("total_duration") is not None else None,
            }
            setattr(self.state, "llm_usage_stats", stats)
            self._optional_request_log(raw, route=route, model_name=model_name, retried=retried, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens)
        except Exception:
            return

    def _optional_request_log(self, raw: Dict[str, Any], *, route: str, model_name: str, retried: bool, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        """Log opcional de requests em JSONL, sem imprimir no console."""
        if not bool(config_get(self.config, "llm_text.log_requests_jsonl_enabled", False)):
            return
        try:
            path = Path(str(config_get(self.config, "llm_text.requests_log_path", "data/logs/llm_requests.jsonl")))
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "time": datetime.now(timezone.utc).isoformat(),
                "route": str(route or "text"),
                "model": str(raw.get("model") or model_name or ""),
                "retried": bool(retried),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "tokens": int(total_tokens),
                "done_reason": str(raw.get("done_reason") or raw.get("finish_reason") or ""),
            }
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            return

    def get_usage_summary(self) -> Dict[str, Any]:
        stats = getattr(self.state, "llm_usage_stats", None)
        if not isinstance(stats, dict):
            return {
                "requests_total": 0,
                "retry_requests_total": 0,
                "prompt_tokens_total": 0,
                "completion_tokens_total": 0,
                "tokens_total": 0,
                "last": {},
                "by_route": {},
            }
        return stats

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers


    def _apply_injection_policy(self, user_text: str) -> None:
        """Gerencia injections sem apagar o conjunto especial da Aiko.

        Pedido do host: manter sempre vivos controller, vision, coder, analyzer,
        system.updates, mode.async/mode.sync, focus.mode e deep memory, porque esse
        conjunto é parte da personalidade/capacidade especial da IA.

        Economia agora vem de:
        - max_tokens adaptativo;
        - contexto/recent_turns menor;
        - respostas locais/cache antes do LLM;
        - trim de tamanho por token_budget;
        - comandos/arte/visão só executam a ferramenta real quando a intenção pede.
        """
        text = (user_text or "").lower()
        preserve_special = bool(config_get(self.config, "token_budget.preserve_special_modules", True))
        if not preserve_special:
            return self._apply_injection_policy_legacy(user_text)

        # Controller fica no prompt como capacidade, mas a ferramenta real só executa via parser/orchestrator + owner/blacklist.
        self.injections.upsert(
            "controller.mode",
            (
                "[CONTROLLER MODE — SEMPRE DISPONÍVEL, USO SOB DEMANDA]\n"
                "A Ai pode controlar PC/app/cmd/navegador/arquivos quando host autorizado pedir. "
                "Nunca finja execução; só confirme após ferramenta real. Respeite owner, blacklist e segurança."
            ),
            priority=95,
        )

        # Visão/coder/analyzer ficam como capacidades mentais, mas execução real continua sob demanda.
        self.injections.upsert(
            "vision.mode",
            (
                "[VISION MODE]\n"
                "Quando houver imagem/tela/anexo visual ou pedido para olhar, use visão como contexto. "
                "Em conversa comum, apenas mantenha consciência de que visão existe; não invente o que não viu."
            ),
            priority=94,
        )
        self.injections.upsert(
            "coder.mode",
            (
                "[CODER MODE]\n"
                "Para código, ZIP, logs, traceback, GitHub ou bug, analise de forma técnica e corrija com patches seguros. "
                "Não acione fluxo coder em conversa casual."
            ),
            priority=93,
        )
        self.injections.upsert(
            "analyzer.mode",
            (
                "[ANALYZER MODE]\n"
                "Se o usuário trouxer problema, arquivo, erro, link ou dúvida técnica, primeiro entenda causa e impacto; "
                "depois responda curto ou profundo conforme necessidade."
            ),
            priority=92,
        )

        self.injections.upsert(
            "mode.async",
            (
                "[MODE ASYNC]\n"
                "Tarefas longas podem rodar com feedback/timer sem travar Discord, voz ou loop principal. "
                "Avise quando estiver processando e entregue resultado ao finalizar."
            ),
            priority=91,
        )

        # Mantém system.updates, mas enxuto; se outro módulo escrever algo mais específico, ele pode sobrescrever.
        self.injections.upsert(
            "system.updates",
            (
                "[SYSTEM UPDATES]\n"
                "Mantenha consciência de mudanças recentes do projeto, permissões, orçamento cloud e status de módulos. "
                "Não explique updates sem necessidade."
            ),
            priority=90,
        )

        # Focus nunca é removido. Se não houver foco explícito, coloca foco leve padrão.
        if "focus.mode" not in getattr(self.injections, "_items", {}):
            self.injections.upsert(
                "focus.mode",
                "[FOCUS MODE]\nFoco atual: responder útil, rápido e natural, sem gastar tokens à toa.",
                priority=89,
            )

        # Deep memory como capacidade: não injeta memória inteira, mas deixa o LLM saber que pode buscar quando necessário.
        self.injections.upsert(
            "deep.memory",
            (
                "[DEEP MEMORY]\n"
                "Memória profunda permanece disponível. Use busca histórica quando host perguntar algo antigo, contexto salvo, "
                "decisão anterior, projeto passado ou continuidade importante. Em mensagens simples, use só memória quente."
            ),
            priority=88,
        )

    def _apply_injection_policy_legacy(self, user_text: str) -> None:
        """Política antiga mantida como fallback config, mas não usada por padrão."""
        text = (user_text or "").lower()
        now = datetime.now(timezone.utc).timestamp()
        policy_prefix = "prompt.injection_policy."
        keywords = self.config.get(policy_prefix + "controller_keywords", []) or []
        needs_controller = any(str(k).lower() in text for k in keywords)
        if needs_controller:
            self.injections.upsert(
                "controller.mode",
                "[CONTROLLER MODE]\nAcione o controller somente quando host pedir app, cmd, terminal, navegador, URL, arquivo ou pasta.",
                priority=95,
            )
        else:
            self.injections.remove("controller.mode")

        update_interval = float(self.config.get(policy_prefix + "system_updates_interval_seconds", 900) or 900)
        wants_update_context = any(k in text for k in ("update", "atualização", "atualizacao", "sistema", "patch", "corrigir"))
        last_system = float(getattr(self.state, "plugin_shared", {}).get("last_system_updates_render_at", 0) or 0)
        if "system.updates" in getattr(self.injections, "_items", {}):
            if wants_update_context or now - last_system >= update_interval:
                self.state.plugin_shared["last_system_updates_render_at"] = now
            else:
                self.injections.remove("system.updates")

        mode_interval = float(self.config.get(policy_prefix + "mode_sync_interval_seconds", 600) or 600)
        wants_mode_context = any(k in text for k in ("modo", "autonomia", "memória", "memoria", "visão", "visao", "sync"))
        last_mode = float(getattr(self.state, "plugin_shared", {}).get("last_mode_sync_render_at", 0) or 0)
        if "mode.sync" in getattr(self.injections, "_items", {}):
            if wants_mode_context or now - last_mode >= mode_interval:
                self.state.plugin_shared["last_mode_sync_render_at"] = now
            else:
                self.injections.remove("mode.sync")

        focus_interval = float(self.config.get(policy_prefix + "focus_mode_interval_seconds", 600) or 600)
        wants_focus_context = any(k in text for k in ("foco", "focus", "tarefa", "projeto", "continua", "continuar"))
        last_focus = float(getattr(self.state, "plugin_shared", {}).get("last_focus_mode_render_at", 0) or 0)
        if "focus.mode" in getattr(self.injections, "_items", {}):
            if wants_focus_context or now - last_focus >= focus_interval:
                self.state.plugin_shared["last_focus_mode_render_at"] = now
            else:
                self.injections.remove("focus.mode")


def config_get(config, key: str, default: Any) -> Any:
    value = config.get(key, default)
    return default if value is None else value
