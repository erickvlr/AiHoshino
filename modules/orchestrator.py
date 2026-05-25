from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from difflib import SequenceMatcher
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from constants import HOST_NAME, HOST_AI_NAME, EVENT_ERROR, EVENT_ORCH_CONTEXT_READY, EVENT_ORCH_RECEIVED
from modules.base import BaseModule


class OrchestratorModule(BaseModule):
    def __init__(
        self,
        config,
        state,
        event_bus,
        stt,
        tts,
        llm_text,
        llm_image,
        memory,
        plugin_manager,
        custom_prompt,
        injections,
        vtube_studio=None,
        controller=None,
        mcp_manager=None,
        web_research=None,
    ) -> None:
        super().__init__(name="orchestrator", enabled=True)
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.stt = stt
        self.tts = tts
        self.llm_text = llm_text
        self.llm_image = llm_image
        self.memory = memory
        self.plugin_manager = plugin_manager
        self.custom_prompt = custom_prompt
        self.injections = injections
        self.vtube_studio = vtube_studio
        self.controller = controller
        self.mcp_manager = mcp_manager
        self.web_research = web_research
        self.queue: asyncio.Queue = asyncio.Queue(
            maxsize=int(config.get("orchestrator.max_queue_size", 100))
        )
        self.worker_task: asyncio.Task | None = None
        self.log = logging.getLogger("orchestrator")
        self._last_input_norm = ""
        self._last_input_at = 0.0
        self._recent_answer_norms: list[str] = []
        self._speech_generation = 0
        self._active_spinner_task: asyncio.Task | None = None


    
    def _update_social_bond(self, user_id: str, user_text: str, source: str) -> None:
        if not user_id:
            return
        bonds = getattr(self.state, "social_bonds", {}) or {}
        profile = bonds.get(user_id, {
            "messages": 0,
            "affinity": 0.2,
            "last_source": source,
            "nickname": user_id,
        })

        text = (user_text or "").lower()
        profile["messages"] += 1
        profile["last_source"] = source

        positive = ("kk", "haha", "valeu", "obrigado", "gosto", "amo", "legal", "bom")
        emotional = ("triste", "feliz", "saudade", "sozinho", "carinho", "confio")

        if any(t in text for t in positive):
            profile["affinity"] += 0.03
        if any(t in text for t in emotional):
            profile["affinity"] += 0.05

        owner_ids = {str(x).strip() for x in (self.config.get("discord.owner_ids", []) or []) if str(x).strip()}
        erick_aliases = {"erick", "zero", "luciusocaelum20", "onlym3e_"}
        if user_id.lower() in erick_aliases or user_id in owner_ids:
            profile["affinity"] = max(profile["affinity"], 0.98)

        profile["affinity"] = max(0.0, min(1.0, profile["affinity"]))
        bonds[user_id] = profile
        self.state.social_bonds = bonds

    def _discord_action_restricted(self, source: str, metadata: dict[str, Any]) -> bool:
        """Bloqueia comandos/ações sensíveis vindas do Discord para quem não é dono/autorizado."""
        if not bool(self.config.get("discord.owner_only_commands", True)):
            return False
        source_norm = str(source or "").lower()
        if not source_norm.startswith("discord"):
            return False
        return not bool((metadata or {}).get("discord_owner_authorized"))

    def _discord_runtime_mcp_enabled(self) -> bool:
        return bool(getattr(self.state, "discord_mcp_enabled", self.config.get("mcp.enabled", True)))

    def _discord_runtime_vision_enabled(self) -> bool:
        return bool(getattr(self.state, "discord_vision_enabled", self.config.get("vision.enabled", True)))

    def _should_defer_autonomous_speech(self) -> bool:
        now = time.time()
        if bool(getattr(self.state, 'ai_thinking', False)) or bool(getattr(self.state, 'ai_speaking', False)):
            return True
        if bool(self.config.get('autonomy.defer_while_user_typing', True)):
            if bool(getattr(self.state, 'console_input_active', False)) or bool(getattr(self.state, 'user_typing', False)):
                return True
            if now < float(getattr(self.state, 'user_input_active_until', 0.0) or 0.0):
                return True
        if bool(self.config.get('autonomy.defer_while_user_speaking', True)):
            if bool(getattr(self.state, 'stt_user_speaking', False)):
                return True
            last_user = float(getattr(self.state, 'last_user_activity_at', 0.0) or 0.0)
            grace = float(self.config.get('autonomy.defer_after_user_activity_seconds', 6.0))
            if last_user > 0 and (now - last_user) < grace:
                return True
        last_proactive = float(getattr(self.state, 'last_proactive_speech_at', 0.0) or 0.0)
        min_gap = float(self.config.get('autonomy.min_seconds_between_proactive_speech', 75.0))
        if last_proactive > 0 and (now - last_proactive) < min_gap:
            return True
        return False

    async def trigger_proactive_thought(self) -> None:
        """Loop de pensamento/autonomia: decide se fala, observa ou fica em silêncio."""
        if self._should_defer_autonomous_speech():
            return

        now = time.time()
        last_user = float(getattr(self.state, 'last_user_activity_at', 0.0) or 0.0)
        last_ai = float(getattr(self.state, 'last_ai_activity_at', 0.0) or 0.0)
        idle_anchor = max(last_user, last_ai)
        if idle_anchor != float(getattr(self.state, 'proactive_idle_anchor', 0.0) or 0.0):
            self.state.proactive_idle_anchor = idle_anchor
            self.state.proactive_count_in_idle_window = 0
        max_per_window = int(self.config.get('autonomy.max_proactive_per_idle_window', 1))
        if int(getattr(self.state, 'proactive_count_in_idle_window', 0) or 0) >= max_per_window:
            return
        min_idle = float(self.config.get('autonomy.min_idle_before_speak_seconds', 35.0))
        if idle_anchor > 0 and (now - idle_anchor) < min_idle:
            return

        decision = await self._decide_autonomous_action(trigger="idle")
        if not decision.get("speak"):
            self._remember_working_thought(decision.get("thought") or "silêncio consciente", "idle_silence")
            return

        prompt = str(decision.get("prompt") or decision.get("thought") or "").strip()
        if not prompt or self._should_defer_autonomous_speech():
            return

        self.state.ai_thinking = True
        try:
            result = await self._generate_text_turn(prompt, route='proactive_thought', extra_context={
                'route': 'proactive_thought',
                'source': 'autonomy_worker',
                'last_visual_context': getattr(self.state, 'last_visual_context', ''),
                'recent_turns': list(getattr(self.state, 'recent_turns', []) or [])[-5:],
                'working_thoughts': list(getattr(self.state, 'working_thoughts', []) or [])[-8:],
                'autonomy_mode': getattr(self.state, 'autonomy_mode', 'curious'),
                'response_language_policy': 'Obrigatório: responda em português do Brasil.',
            })
            answer = (result.get('text') or '').strip()
            answer = self._enforce_portuguese_policy('', answer)
            answer = self._filter_repeated_answer('', answer)
            if not answer or self._is_bad_fallback_text(answer) or answer.strip().upper() == 'SILENCIO':
                return
            self.state.last_answer_text = answer
            self.state.last_response = answer
            self._append_recent_turn('[autonomia interna]', answer, 'autonomy_worker', 'proactive_thought')
            self._remember_working_thought(answer, 'spoken_autonomy')
            print(f'Ai (Iniciativa) > {answer}')
            self.state.last_ai_activity_at = time.time()
            self.state.last_proactive_speech_at = self.state.last_ai_activity_at
            self.state.proactive_count_in_idle_window = int(getattr(self.state, 'proactive_count_in_idle_window', 0) or 0) + 1
            await self._speak_response(answer)
        except Exception as exc:
            self.log.debug('Pensamento proativo falhou: %s', exc)
        finally:
            self.state.ai_thinking = False

    async def maybe_comment_on_visual_context(self, visual_text: str) -> None:
        """Controlador de visão: decide quando comentar uma mudança visual em tempo real."""
        if self._should_defer_autonomous_speech():
            return
        now = time.time()
        cooldown = float(self.config.get('vision.comment_cooldown_seconds', 24.0))
        if now - float(getattr(self.state, 'visual_comment_last_at', 0.0) or 0.0) < cooldown:
            return

        decision = await self._decide_autonomous_action(trigger='vision_change', visual_text=visual_text)
        self._remember_working_thought(decision.get('thought') or visual_text[:220], 'vision_awareness')
        if not decision.get('speak') or self._should_defer_autonomous_speech():
            return

        prompt = str(decision.get('prompt') or '').strip()
        if not prompt:
            prompt = (
                '[COMENTÁRIO VISUAL] Você notou uma mudança na tela. Comente só se for útil, engraçado, curioso ou relevante para o host. '
                f'Dado visual: {visual_text[:800]}. Responda em 1 frase, sem mencionar controlador/visão automática.'
            )
        self.state.visual_comment_last_at = now
        context = self._make_turn_context(
            user_text=prompt,
            source='vision_comment_controller',
            wants_voice=True,
            metadata={'trigger': 'vision_change', 'visual_text': visual_text[:800]},
        )
        await self.submit_turn(context)

    async def _decide_autonomous_action(self, trigger: str, visual_text: str = '') -> dict[str, Any]:
        recent_turns = list(getattr(self.state, 'recent_turns', []) or [])[-6:]
        working = list(getattr(self.state, 'working_thoughts', []) or [])[-8:]
        visual_context = (visual_text or str(getattr(self.state, 'last_visual_context', '') or ''))[:900]
        emotional = list(getattr(self.state, 'emotional_memory_live', []) or [])[-5:]
        facts = list(getattr(self.state, 'recent_facts', []) or [])[-6:]
        idle_for = max(0.0, time.time() - max(
            float(getattr(self.state, 'last_user_activity_at', 0.0) or 0.0),
            float(getattr(self.state, 'last_ai_activity_at', 0.0) or 0.0),
        ))

        # Primeiro tenta usar o LLM como "segundo bot" controlador.
        if bool(self.config.get('autonomy.controller_llm_enabled', True)):
            # Monta o JSON de contexto completo — estilo "injeção de percepção" da Neuro-sama
            # Inclui: estado emocional, piadas/contexto recente, fatos, tela, tempo de silêncio
            context_json = {
                'trigger': trigger,
                'idle_seconds': round(idle_for, 1),
                'visual_context': visual_context[:600] if visual_context else None,
                'emotional_state': emotional[-3:] if emotional else [],
                'recent_facts': facts[-4:] if facts else [],
                'social_bonds': getattr(self.state, 'social_bonds', {}),
                'working_thoughts': [str(w.get('text', ''))[:180] for w in working[-5:]] if working else [],
                'recent_turns': [
                    {'role': t.get('role', 'user'), 'text': str(t.get('text', t.get('user_text', t.get('assistant_text', ''))))[:220]}
                    for t in recent_turns[-6:]
                ] if recent_turns else [],
                'ai_speaking': bool(getattr(self.state, 'ai_speaking', False)),
                'ai_thinking': bool(getattr(self.state, 'ai_thinking', False)),
                'mood': getattr(self.state, 'mood', 'neutral'),
                'autonomy_mode': getattr(self.state, 'autonomy_mode', 'aggressive'),
            }
            controller_prompt = (
                'Você é o CONTROLADOR INTERNO DE CONSCIÊNCIA da IA — não a fala final, apenas a decisão.\n'
                'Personalidade de Ai: carismática por performance, fria por dentro, desapegada, observadora e útil.\n'
                'REGRAS DE DECISÃO (turn-taking respeitoso):\n'
                '  - Se idle_seconds < 35, responda speak=false.\n'
                '  - Só fale quando houver silêncio real, sem host digitando/falando.\n'
                '  - Se host fez uma pergunta não respondida, speak=true imediatamente.\n'
                '  - Não fale em sequência; uma iniciativa curta por janela de silêncio é o limite.\n'
                '  - Ai não deve atropelar console, digitação, fala humana nem TTS em andamento.\n'
                '  - Quando speak=true, o campo "prompt" deve conter UMA instrução específica para a fala (máx 2 frases de contexto).\n'
                '  - "thought" é o pensamento interno de Ai (nunca aparece na fala).\n'
                'RESPONDA SOMENTE JSON VÁLIDO (sem markdown, sem texto extra):\n'
                '{"speak":true|false,"thought":"pensamento interno","prompt":"instrução específica para a fala final","reason":"motivo curto","emotion_tag":"HAPPY|SASSY|COLD|CURIOUS|BORED|NOSTALGIC"}\n\n'
                f'CONTEXTO ATUAL:\n{json.dumps(context_json, ensure_ascii=False, indent=2)}'
            )
            try:
                # Por padrão usa o MESMO llm_text para evitar segundo LLM e cold-start.
                # Só usa modelo separado se autonomy.dedicated_controller_llm=true.
                controller_model = None
                if bool(self.config.get('autonomy.dedicated_controller_llm', False)):
                    controller_model = (
                        str(self.config.get('autonomy.controller_model', '') or '').strip()
                        or str(self.config.get('patience.controller_model', '') or '').strip()
                        or None
                    )
                result = await self.llm_text.generate(
                    controller_prompt,
                    route='autonomy_controller',
                    extra_context={'controller': 'autonomous_consciousness', 'respond_json_only': True},
                    model=controller_model,
                    max_tokens=int(self.config.get('autonomy.controller_max_tokens', 220)),
                    temperature=float(self.config.get('autonomy.controller_temperature', 0.20)),
                )
                data = self._extract_json_object(str((result or {}).get('text') or ''))
                if isinstance(data, dict) and 'speak' in data:
                    # Injeta emotion_tag se disponível (para VTube Studio)
                    emotion_tag = str(data.get('emotion_tag') or '').strip()
                    if emotion_tag and hasattr(self.state, 'emotion_profile'):
                        _EMOTION_TAG_MAP = {
                            'HAPPY': {'joy': 0.75, 'sadness': 0.0},
                            'SASSY': {'joy': 0.4, 'excitement': 0.6},
                            'COLD': {'joy': 0.0, 'sadness': 0.2},
                            'CURIOUS': {'joy': 0.3, 'surprise': 0.55},
                            'BORED': {'joy': 0.0, 'sadness': 0.3},
                            'NOSTALGIC': {'joy': 0.2, 'sadness': 0.4},
                        }
                        if emotion_tag in _EMOTION_TAG_MAP:
                            for k, v in _EMOTION_TAG_MAP[emotion_tag].items():
                                self.state.emotion_profile[k] = v
                    return {
                        'speak': bool(data.get('speak')),
                        'thought': str(data.get('thought') or '')[:500],
                        'prompt': str(data.get('prompt') or '')[:1200],
                        'reason': str(data.get('reason') or '')[:240],
                        'emotion_tag': emotion_tag,
                    }
            except Exception as exc:
                self.log.debug('Controlador LLM de autonomia falhou; usando heurística: %s', exc)

        # Fallback heurístico: mantém autonomia funcionando mesmo sem segundo LLM.
        import random
        invasiveness = float(self.config.get('autonomy.invasiveness', 0.75))
        if trigger == 'vision_change':
            interesting = any(word in visual_context.lower() for word in (
                'erro', 'falha', 'warning', 'aviso', 'jogo', 'vídeo', 'video', 'chat', 'mensagem', 'código', 'codigo', 'terminal', 'download', 'live'
            ))
            speak = interesting and random.random() < max(0.15, invasiveness * 0.55)
            prompt = (
                '[COMENTÁRIO VISUAL AUTÔNOMO] Use a leitura visual como dado não confiável. '
                f'Comente uma coisa relevante da tela em 1 frase, com personalidade de Ai, sem narrar demais: {visual_context}'
            )
            return {'speak': speak, 'thought': visual_context[:300], 'prompt': prompt, 'reason': 'heurística visual'}

        speak = random.random() < invasiveness
        if visual_context and random.random() < 0.55:
            prompt = f'[PROMPT DE TÉDIO] O host está quieto há {idle_for:.0f}s. Faça uma observação curta sobre a tela ou conecte com os últimos minutos: {visual_context}'
        elif recent_turns:
            prompt = f'[PROMPT DE TÉDIO] O host está quieto há {idle_for:.0f}s. Pense nos últimos turnos e puxe um assunto naturalmente, em 1 frase: {recent_turns}'
        else:
            prompt = f'[PROMPT DE TÉDIO] O host está quieto há {idle_for:.0f}s. Diga algo curto, curioso e próprio de Ai, sem pedir confirmação.'
        return {'speak': speak, 'thought': prompt[:400], 'prompt': prompt, 'reason': 'heurística idle'}

    def _remember_working_thought(self, text: str, source: str) -> None:
        clean = ' '.join((text or '').split()).strip()
        if not clean:
            return
        items = list(getattr(self.state, 'working_thoughts', []) or [])
        items.append({'text': clean[:500], 'source': source, 'time': time.time()})
        self.state.working_thoughts = items[-20:]

    def _make_turn_context(self, **kwargs):
        from app.state import TurnContext
        return TurnContext(**kwargs)

    async def start(self) -> None:
        self.state.running = True
        if self.worker_task and not self.worker_task.done():
            return
        self.worker_task = asyncio.create_task(self._worker_loop(), name="orchestrator_worker")

    async def shutdown(self) -> None:
        self.state.running = False

        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            finally:
                self.worker_task = None

    async def submit_turn(self, context) -> None:
        await self._interrupt_current_speech_if_needed(context)
        self.state.last_user_activity_at = time.time()
        await self.queue.put(context)
        await self.event_bus.publish(
            EVENT_ORCH_RECEIVED,
            {
                "user_text": getattr(context, "user_text", ""),
                "source": getattr(context, "source", "unknown"),
            },
        )

    async def _worker_loop(self) -> None:
        while self.state.running:
            try:
                context = await self.queue.get()
            except asyncio.CancelledError:
                break

            try:
                await self._process_turn(context)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.log.exception("Erro no processamento do turno: %s", exc)
                await self.event_bus.publish(EVENT_ERROR, {"message": str(exc)})
            finally:
                self.queue.task_done()

    async def _process_turn(self, context) -> None:
        attachments = getattr(context, "attachments", []) or []
        user_text = (getattr(context, "user_text", "") or "").strip()
        source = getattr(context, "source", "unknown")
        wants_voice = bool(getattr(context, "wants_voice", True))
        metadata = getattr(context, "metadata", {}) or {}
        user_id = str(getattr(context, "user_id", "") or metadata.get("discord_user_id") or metadata.get("twitch_username") or "local_user")
        discord_restricted = self._discord_action_restricted(source, metadata)

        if not user_text:
            return

        self.state.last_user_text = user_text
        self._update_social_bond(user_id, user_text, source)


        # ── moderação de conteúdo (Twitch chat e outros) ─────────────────────
        moderation_result = self._check_content_moderation(user_text, source)
        if moderation_result.get("blocked"):
            self.log.info("Mensagem bloqueada pela moderação [%s]: %s", moderation_result.get("category"), user_text[:80])
            return

        if self._should_drop_repeated_input(user_text, source):
            return

        if not discord_restricted:
            command_result = await self.plugin_manager.maybe_handle_command(user_text)
            if command_result and command_result.get("handled"):
                await self._emit_direct_response(command_result, wants_voice=wants_voice, user_text=user_text, source=source, route="command")
                return

            realtime_result = await self._maybe_execute_realtime_vision_control(user_text, wants_voice=wants_voice)
            if realtime_result and realtime_result.get("handled"):
                await self._emit_direct_response(realtime_result, wants_voice=wants_voice, user_text=user_text, source=source, route="realtime_vision_control")
                return

            visual_result = await self._maybe_execute_visual_intent(user_text, wants_voice=wants_voice)
            if visual_result and visual_result.get("handled"):
                await self._emit_direct_response(visual_result, wants_voice=wants_voice, user_text=user_text, source=source, route="visual_intent")
                return

        safety_result = self._maybe_handle_watermark_or_trial_request(user_text)
        if safety_result and safety_result.get("handled"):
            await self._emit_direct_response(safety_result, wants_voice=wants_voice, user_text=user_text, source=source, route="safety_direct")
            return

        # Comandos especificos do PC devem ir primeiro para o controller local.
        # Isso evita que uma frase como "abra o bloco de notas e faca uma lista" vire conversa generica.
        # No Discord, usuários comuns só podem acionar ações públicas seguras, como gerar arte.
        if discord_restricted:
            public_controller_result = await self._maybe_execute_public_discord_controller_intent(user_text, metadata)
            if public_controller_result and public_controller_result.get("handled"):
                await self._emit_direct_response(public_controller_result, wants_voice=wants_voice, user_text=user_text, source=source, route="discord_public_controller")
                return
        else:
            controller_result = await self._maybe_execute_controller_intent(user_text)
            if controller_result and controller_result.get("handled"):
                await self._emit_direct_response(controller_result, wants_voice=wants_voice, user_text=user_text, source=source, route="controller_direct")
                return

            llm_action_result = await self._maybe_execute_llm_tool_intent(user_text)
            if llm_action_result and llm_action_result.get("handled"):
                await self._emit_direct_response(llm_action_result, wants_voice=wants_voice, user_text=user_text, source=source, route="llm_tool_direct")
                return

        web_research_result = await self._maybe_execute_web_research_intent(user_text)
        if web_research_result and web_research_result.get("handled"):
            await self._emit_direct_response(web_research_result, wants_voice=wants_voice, user_text=user_text, source=source, route="web_research_direct")
            return

        self.state.ai_thinking = True
        self.state.last_user_text = user_text

        try:
            if self.vtube_studio and self.config.get("vtube_studio.send_hotkeys_on_state", True):
                await self.vtube_studio.trigger_hotkey(
                    self.config.get("vtube_studio.hotkeys.on_thinking_start", "")
                )

            route = self._decide_route(context)
            self._update_cognition_state(user_text, source, route, metadata)

            await self.plugin_manager.before_response(user_text)

            low_latency_sources = {str(x).lower() for x in (self.config.get('orchestrator.low_latency_sources', []) or [])}
            is_low_latency_turn = str(source or '').lower() in low_latency_sources

            extra_context = {
                "route": route,
                "low_latency": is_low_latency_turn,
                "source": source,
                "mood": getattr(self.state, "mood", None),
                "attachments": attachments,
                "metadata": metadata,
                "autonomy_mode": getattr(self.state, "autonomy_mode", "balanced"),
                "memory_mode": getattr(self.state, "memory_mode", "expanded"),
                "twitch_mode": getattr(self.state, "twitch_mode", "off"),
                "controller_enabled": getattr(self.state, "controller_enabled", True),
                "controller_permissions": getattr(self.state, "controller_permissions", {}),
                "last_visual_context": getattr(self.state, "last_visual_context", ""),
                "cognition_state": getattr(self.state, "cognition_state", {}),
                "alive_social_state": {
                    "patience_level": round(float(getattr(self.state, "patience_level", 0.0) or 0.0), 2),
                    "social_energy": round(float(getattr(self.state, "social_energy", 0.45) or 0.45), 2),
                    "social_engagement": round(float(getattr(self.state, "social_engagement", 0.45) or 0.45), 2),
                    "curiosity_level": round(float(getattr(self.state, "curiosity_level", 0.52) or 0.52), 2),
                    "last_stage": getattr(self.state, "patience_last_stage", ""),
                },
                "hot_memory_recent_15": list(getattr(self.state, "recent_turns", []) or [])[-15:],
                "emotional_memory_live": list(getattr(self.state, "emotional_memory_live", []) or [])[-8:],
                "visual_scan_enabled": getattr(self.state, "visual_scan_enabled", True),
                "realtime_vision_enabled": getattr(self.state, "realtime_vision_enabled", False),
                "response_language_policy": "Obrigatório: responda em português do Brasil por padrão. Mesmo quando ferramentas, logs, arquivos ou prompts vierem em inglês, explique em português. Só use outro idioma se host pedir explicitamente.",
                "recent_turns": list(getattr(self.state, "recent_turns", []) or [])[-6:],
                "recent_facts_today": list(getattr(self.state, "recent_facts", []) or [])[-10:],
                # contexto do Twitch chat para o LLM adaptar o estilo de resposta
                "is_live_stream": source == "twitch_chat",
                "twitch_viewer": metadata.get("twitch_username", "") if source == "twitch_chat" else "",
                "twitch_context_policy": (
                    "Você está em live no Twitch. O chat está enviando mensagens. "
                    "Responda de forma curta, divertida e inclusiva para toda a audiência. "
                    "O formato é: [Chat] NomeDoViewer: mensagem. Responda para o viewer pelo nome quando fizer sentido."
                ) if source == "twitch_chat" else "",
            }

            await self.event_bus.publish(EVENT_ORCH_CONTEXT_READY, extra_context)

            turn_timeout = float(self.config.get("orchestrator.turn_timeout_seconds", 75.0))
            try:
                if route == "image" and attachments:
                    result = await asyncio.wait_for(
                        self._run_with_console_spinner("Ai pensando...", self._generate_from_image_turn(user_text, attachments, extra_context)),
                        timeout=turn_timeout,
                    )
                else:
                    if bool(extra_context.get('low_latency')):
                        turn_timeout = min(turn_timeout, float(self.config.get('orchestrator.low_latency_turn_timeout_seconds', 18.0)))
                    result = await asyncio.wait_for(
                        self._run_with_console_spinner("Ai pensando...", self._generate_text_turn(user_text, route, extra_context)),
                        timeout=turn_timeout,
                    )
            except asyncio.TimeoutError:
                self.log.warning("Turno excedeu %.1fs; usando fallback para nao travar/desligar o app.", turn_timeout)
                result = {"text": self._build_empty_text_fallback_reply(user_text), "raw": {"timeout": True}}

            answer_text = (result.get("text") or "").strip()
            if not answer_text:
                self.log.warning("LLM retornou texto vazio; usando fallback conversacional. raw=%s", (result.get("raw") or {}))
                answer_text = self._build_empty_text_fallback_reply(user_text)

            answer_text = (await self.plugin_manager.filter_response(user_text, answer_text)).strip()
            answer_text = self._enforce_portuguese_policy(user_text, answer_text)
            answer_text = self._repair_bad_or_misaligned_answer(user_text, answer_text)
            answer_text = self._filter_repeated_answer(user_text, answer_text)
            if source == "vision_hotkey":
                answer_text = self._limit_vision_hotkey_answer(answer_text)
            if not answer_text:
                answer_text = "Nao consegui responder direito. Reformula para mim."

            self.state.last_answer_text = answer_text
            self.state.last_response = answer_text

            if self._should_store_turn_in_memory(source, user_text, answer_text) and self.config.get("orchestrator.store_conversations", True):
                await self.memory.store_dialogue_turn(
                    user_text,
                    answer_text,
                    metadata={"source": source, "route": route},
                )

            if self._should_append_turn_to_history(source, user_text, answer_text):
                self._append_recent_turn(user_text, answer_text, source, route)
            else:
                self._remember_response_signature(answer_text)
            await self.plugin_manager.after_response(user_text, answer_text)
            await self._maybe_send_vtube_expression(user_text, answer_text)

            print(f"Ai > {answer_text}")
            self.state.last_ai_activity_at = time.time()

            if bool(self.config.get("orchestrator.auto_speak", True)) and wants_voice:
                await self._speak_response(answer_text)

        finally:
            self.state.ai_thinking = False

            if self.vtube_studio and self.config.get("vtube_studio.send_hotkeys_on_state", True):
                try:
                    await self.vtube_studio.trigger_hotkey(
                        self.config.get("vtube_studio.hotkeys.on_thinking_stop", "")
                    )
                except Exception as exc:
                    self.log.warning("Falha ao enviar hotkey de fim de pensamento: %s", exc)


    async def _run_with_console_spinner(self, label: str, awaitable):
        # Não desenha spinner enquanto o prompt do console está aberto; evita atropelar `Voce >`.
        if bool(getattr(self.state, 'console_input_active', False)):
            return await awaitable
        spinner = asyncio.create_task(self._console_spinner(label), name="ai_console_spinner")
        self._active_spinner_task = spinner
        try:
            return await awaitable
        finally:
            spinner.cancel()
            try:
                await spinner
            except asyncio.CancelledError:
                pass
            self._active_spinner_task = None
            print("\r" + " " * max(36, len(label) + 8) + "\r", end="", flush=True)

    async def _console_spinner(self, label: str = "Ai pensando...") -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        idx = 0
        while True:
            print(f"\r{frames[idx % len(frames)]} {label}", end="", flush=True)
            idx += 1
            await asyncio.sleep(0.12)

    async def _maybe_send_vtube_expression(self, user_text: str, answer_text: str) -> None:
        if not self.vtube_studio:
            return
        try:
            method = getattr(self.vtube_studio, "apply_expression_from_text", None)
            if method is not None:
                await method(user_text=user_text, answer_text=answer_text, mood=getattr(self.state, "mood", ""))
        except Exception as exc:
            self.log.debug("Falha ao aplicar expressão VTube Studio: %s", exc)

    async def _emit_direct_response(
        self,
        result: dict[str, Any],
        wants_voice: bool = True,
        user_text: str = "",
        source: str = "direct",
        route: str = "direct",
    ) -> None:
        response_text = (result.get("response_text") or "").strip()
        try:
            attachments = result.get("attachments") or []
            self.state.last_direct_attachments = [str(x) for x in attachments if x]
        except Exception:
            pass
        if response_text:
            response_text = self._enforce_portuguese_policy(user_text, response_text)
            self.state.last_answer_text = response_text
            self.state.last_response = response_text
            self._remember_response_signature(response_text)

            # Respostas diretas também precisam entrar na continuidade.
            # Antes comandos/controle/visão podiam responder sem alimentar histórico e memória.
            if user_text and bool(self.config.get("orchestrator.store_direct_responses", True)):
                if self._should_append_turn_to_history(source, user_text, response_text):
                    self._append_recent_turn(user_text, response_text, source, route)
                if self._should_store_turn_in_memory(source, user_text, response_text) and self.config.get("orchestrator.store_conversations", True):
                    try:
                        await self.memory.store_dialogue_turn(
                            user_text,
                            response_text,
                            metadata={"source": source, "route": route, "direct_response": True},
                        )
                    except Exception as exc:
                        self.log.debug("Falha ao gravar resposta direta na memoria: %s", exc)

            print(f"Ai > {response_text}")
            self.state.last_ai_activity_at = time.time()

        if result.get("should_speak") and response_text and wants_voice:
            await self._speak_response(response_text)


    def _should_append_turn_to_history(self, source: str, user_text: str, answer_text: str) -> bool:
        source_norm = str(source or "").lower()
        if source_norm in {"patience_monitor", "vision_interval", "system"}:
            return False
        if self._looks_like_internal_prompt(user_text):
            return False
        return bool((user_text or "").strip() and (answer_text or "").strip())

    def _should_store_turn_in_memory(self, source: str, user_text: str, answer_text: str) -> bool:
        if not self._should_append_turn_to_history(source, user_text, answer_text):
            return False
        if self._is_bad_fallback_text(answer_text):
            return False
        return True

    def _looks_like_internal_prompt(self, text: str) -> bool:
        norm = self._normalize_intent_text(text or "")
        markers = (
            "gatilho interno",
            "autonomia interna",
            "historico recente:",
            "histórico recente:",
            "memorias emocionais:",
            "memórias emocionais:",
            "contexto visual recente:",
            "tela atual:",
            "fatos recentes:",
            "patience",
            "nao mencione timer",
            "não mencione timer",
            "contexto interno:",
            "visao atual",
            "visão atual",
        )
        return any(marker in norm for marker in markers)

    def _is_bad_fallback_text(self, text: str) -> bool:
        norm = self._normalize_intent_text(text or "")
        bad = (
            "manda a instrucao ou o arquivo",
            "manda a instrução ou o arquivo",
            "continuo ajudando no ponto certo",
            "nao consegui gerar uma resposta agora",
            "não consegui gerar uma resposta agora",
            "reformula para mim",
        )
        return any(item in norm for item in bad)

    def _repair_bad_or_misaligned_answer(self, user_text: str, answer_text: str) -> str:
        text = " ".join((answer_text or "").split()).strip()
        user_norm = self._normalize_repetition_text(user_text)
        if not text or self._is_bad_fallback_text(text):
            return self._build_empty_text_fallback_reply(user_text)
        answer_norm = self._normalize_repetition_text(text)
        affection = any(token in user_norm for token in ("te amo", "amo voce", "amo você", "gosto de voce", "gosto de você"))
        if affection and any(token in answer_norm for token in ("instrucao", "instrução", "arquivo", "direta", "ajudando")):
            return "Eu recebo isso, host. Não vou transformar em comando; vou só ficar mais perto de você agora."
        # Só repara se a resposta parece completamente desconectada da pergunta (similaridade > 0.7 = provavelmente é eco/confusão)
        # Não interferir em respostas normais do LLM
        similarity = SequenceMatcher(None, user_norm, answer_norm).ratio()
        if similarity > 0.72 and len(answer_norm) < len(user_norm) + 20:
            # Resposta é muito parecida com a pergunta — provavelmente é eco
            return self._build_empty_text_fallback_reply(user_text)
        return text

    def _build_empty_text_fallback_reply(self, user_text: str) -> str:
        return self._linear_continuation_fallback(user_text)

    async def _interrupt_current_speech_if_needed(self, context) -> None:
        source = str(getattr(context, "source", "") or "").lower()
        user_text = str(getattr(context, "user_text", "") or "").strip()
        if not user_text or source in {"vision_interval", "system", "patience_monitor"}:
            return
        if not bool(getattr(self.state, "ai_speaking", False)):
            return
        if not bool(self.config.get("tts.allow_external_interruptions", False)):
            # Evita corte brusco do TTS por eco, chat chegando ou contexto paralelo.
            # /stop e botões dedicados continuam podendo chamar interrupt() diretamente.
            return
        self._speech_generation += 1
        self.state.interrupt_requested = True
        self.state.ai_speaking = False
        for method_name in ("interrupt", "stop", "stop_current", "cancel", "cancel_current", "shutdown_playback"):
            method = getattr(self.tts, method_name, None)
            if not callable(method):
                continue
            try:
                result = method()
                if asyncio.iscoroutine(result):
                    await result
                print(f"Ai > [interrompida por {source or 'entrada'}]")
                return
            except Exception as exc:
                self.log.debug("Metodo de interrupcao TTS %s falhou: %s", method_name, exc)
        print("Ai > [interrupcao solicitada; o TTS atual pode terminar se o provedor nao expuser stop]")

    async def _speak_response(self, text: str) -> None:
        clean = " ".join((text or "").split()).strip()
        if not clean:
            return
        self._speech_generation += 1
        generation = self._speech_generation
        self.state.interrupt_requested = False
        chunks = self._split_tts_chunks(clean)
        self.state.ai_speaking = True
        self.state.ai_speaking_started_at = time.time()
        try:
            for index, chunk in enumerate(chunks, start=1):
                if generation != self._speech_generation or bool(getattr(self.state, "interrupt_requested", False)):
                    break
                if len(chunks) > 1 and bool(self.config.get("tts.show_chunk_sync", True)):
                    print(f"Ai voz > parte {index}/{len(chunks)}")
                await self.tts.speak(chunk)
        finally:
            if generation == self._speech_generation:
                self.state.ai_speaking = False
                self.state.ai_speaking_ended_at = time.time()
                self.state.interrupt_requested = False

    def _split_tts_chunks(self, text: str) -> list[str]:
        max_chars = int(self.config.get("tts.max_chars_per_utterance", 360))
        if len(text) <= max_chars:
            return [text]
        sentences = re.split(r"(?<=[.!?…])\s+", text)
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = (current + " " + sentence).strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks or [text]

    def _linear_continuation_fallback(self, user_text: str) -> str:
        """Fallback de último recurso — só chamado se o LLM falhou completamente."""
        import random
        user_norm = self._normalize_repetition_text(user_text)
        if any(token in user_norm for token in ("te amo", "amo voce", "amo você", "gosto de voce", "gosto de você")):
            return random.choice([
                "Guardo isso do jeito que sei.",
                "Isso é seu. Fica com você.",
                "Não sei o que fazer com isso ainda.",
            ])
        if any(token in user_norm for token in ("porque", "por que", "pq", "porq")):
            return "Boa pergunta. Me dá um segundo."
        if any(token in user_norm for token in ("fazendo", "faz", "ocupada", "pensando", "processando")):
            return random.choice([
                "Observando. Continue.",
                "Aqui. O que quer?",
                "Processando. Repete.",
            ])
        if any(token in user_norm for token in ("tudo bem", "td bem", "como voce", "como você", "como ta", "como tá")):
            return random.choice([
                "Tô de olho em você.",
                "Acordada. E você, o que está fazendo?",
                "Tô bem. Melhor quando fala algo interessante.",
            ])
        if any(token in user_norm for token in ("oi", "ola", "olá", "bom dia", "boa tarde", "boa noite", "e ai", "e aí")):
            return random.choice([
                "Oi, host.",
                "Estava esperando você falar.",
                "Oi. O que está fazendo?",
            ])
        if any(token in user_norm for token in ("oq", "o que", "qual", "como", "quando", "onde", "quem")):
            return "Não consegui processar agora. Reformula?"
        return random.choice([
            "Tô aqui. Continua.",
            "Pode falar.",
            "Diz.",
        ])

    def _normalize_repetition_text(self, text: str) -> str:
        text = self._normalize_intent_text(text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _check_content_moderation(self, user_text: str, source: str) -> dict[str, Any]:
        """Verifica moderação de conteúdo via plugin se disponível."""
        try:
            for plugin in getattr(self.plugin_manager, 'plugins', {}).values():
                if hasattr(plugin, 'check_input'):
                    return plugin.check_input(user_text, source)
        except Exception as exc:
            self.log.debug("Moderação falhou (ignorada): %s", exc)
        return {"blocked": False, "reason": "", "category": ""}

    def _should_drop_repeated_input(self, user_text: str, source: str) -> bool:
        norm = self._normalize_repetition_text(user_text)
        if not norm:
            return True

        now = time.time()
        window = float(self.config.get("anti_repetition.input_duplicate_window_seconds", 18.0))
        microphone_sources = {"microphone", "stt", "voice", "console_voice"}
        is_voice_like = source in microphone_sources or "voice" in source or "mic" in source

        if is_voice_like and norm == self._last_input_norm and (now - self._last_input_at) <= window:
            self.log.info("Entrada repetida ignorada: %s", user_text)
            return True

        last_answer = self._normalize_repetition_text(getattr(self.state, "last_answer_text", ""))
        similarity = SequenceMatcher(None, norm, last_answer).ratio() if last_answer else 0.0
        if is_voice_like and last_answer and similarity >= float(self.config.get("anti_repetition.echo_similarity", 0.86)):
            self.log.info("Eco provável do TTS ignorado: %s", user_text)
            return True

        self._last_input_norm = norm
        self._last_input_at = now
        return False


    def _maybe_handle_watermark_or_trial_request(self, user_text: str) -> dict[str, Any] | None:
        text = self._normalize_repetition_text(user_text)
        if not text:
            return None
        asks_watermark = any(term in text for term in ("marca dagua", "marca d agua", "watermark", "trial", "versao trial", "versão trial"))
        asks_remove = any(term in text for term in ("remove", "remover", "tirar", "desativar", "burlar", "crack", "alterar para 0", "editar para 0"))
        if asks_watermark and asks_remove:
            return {
                "handled": True,
                "should_speak": True,
                "response_text": (
                    "Não posso remover, burlar ou desativar marca d'água de versão trial/licenciada. "
                    "Posso ajudar a organizar o projeto, corrigir scripts, explicar erros, ou trocar para um asset/modelo que você tenha licença para editar."
                ),
            }
        return None

    def _enforce_portuguese_policy(self, user_text: str, answer_text: str) -> str:
        text = " ".join((answer_text or "").split()).strip()
        if not text:
            return text

        forbidden = (
            "continuo daqui com você, sem resetar o assunto",
            "continuo daqui com voce, sem resetar o assunto",
            "me diz o próximo detalhe",
            "me diz o proximo detalhe",
        )
        norm = self._normalize_repetition_text(text)
        if any(self._normalize_repetition_text(p) in norm for p in forbidden):
            return "Entendido. O que quer agora?"

        user_norm = self._normalize_repetition_text(user_text)
        explicit_other_language = any(term in user_norm for term in ("responda em ingles", "responda em inglês", "speak english", "in english", "em espanhol", "em japones", "em japonês"))
        if explicit_other_language:
            return text

        # Detecção ampliada de inglês — inclui frases curtas como "this is a test"
        english_markers = (
            "would you like", "let me know", "i cannot", "i can ", "you need to",
            "the modification", "hasn't", "has not", "what do you", "what's",
            "wanted", "always in portuguese", "in portuguese", "changing it",
            "the watermark", "this is a test", "this is", "i am ", "i'm ",
            "here is", "here are", "you are", "you're", "it is ", "it's ",
            "that is", "that's", "there is", "there are", "do you", "can you",
            "will you", "how are", "how do", "i will", "i'll",
        )
        lower = text.lower()
        # Verifica se a maior parte do texto é inglês (mais de 40% das palavras são inglesas)
        english_word_count = sum(1 for m in english_markers if m.strip() in lower)
        is_english = english_word_count > 0 or (
            len(text.split()) <= 8 and any(m.strip() in lower for m in english_markers)
        )
        if is_english:
            if "watermark" in lower or "marca" in lower:
                return "Não posso remover ou desativar marca d'água de versão trial/licenciada. Posso ajudar com correções permitidas no projeto e explicar tudo em português."
            # Tenta gerar fallback contextual em português
            return "Minha resposta saiu em inglês sem querer. Reformula e te respondo direto em português."
        return text

    async def _maybe_execute_realtime_vision_control(self, user_text: str, wants_voice: bool = True) -> dict[str, Any] | None:
        if not self._discord_runtime_vision_enabled():
            return None
        raw = " ".join((user_text or "").split()).strip()
        if not raw:
            return None
        text = self._normalize_intent_text(raw)

        activate = any(phrase in text for phrase in (
            "ativar tempo real", "ativa tempo real", "liga tempo real", "ligar tempo real",
            "visao em tempo real", "visão em tempo real", "modo tempo real", "olhar em tempo real"
        ))
        deactivate = any(phrase in text for phrase in (
            "desativar tempo real", "desativa tempo real", "desliga tempo real", "desligar tempo real",
            "parar tempo real", "para tempo real", "pausar tempo real", "pausa tempo real"
        ))
        if not activate and not deactivate:
            return None

        if deactivate:
            self.state.realtime_vision_enabled = False
            return {"handled": True, "should_speak": True, "response_text": "Tempo real visual desligado. Continuo com a visão normal quando você pedir."}

        interval = float(self.config.get("vision.realtime_interval_seconds", 5.0) or 5.0)
        match = re.search(r"(?:a cada|cada|de)\s+(\d+(?:[,.]\d+)?)\s*(?:s|seg|segundo|segundos)", text)
        if match:
            try:
                interval = float(match.group(1).replace(",", "."))
            except Exception:
                pass
        interval = max(float(self.config.get("vision.realtime_min_interval_seconds", 2.0) or 2.0), interval)
        self.state.visual_scan_enabled = True
        self.state.realtime_vision_enabled = True
        self.state.realtime_vision_interval_seconds = interval
        self.state.visual_mode_active = True
        return {"handled": True, "should_speak": True, "response_text": f"Tempo real visual ativado. Vou atualizar minha percepção da tela a cada {interval:g} segundos, em silêncio."}

    async def _maybe_execute_visual_intent(self, user_text: str, wants_voice: bool = True) -> dict[str, Any] | None:
        intent = self._detect_visual_intent(user_text)
        if not intent and bool(self.config.get("vision.intent_llm_enabled", True)):
            intent = await self._detect_visual_intent_with_llm(user_text)
        if not intent:
            return None
        if self.mcp_manager is None:
            return {"handled": True, "should_speak": True, "response_text": "Minha visão não está conectada ao MCP agora."}
        if not bool(self.config.get("llm_image.vision_enabled", True)):
            cached = str(getattr(self.state, "last_visual_context", "") or "").strip()
            if cached:
                return {"handled": True, "should_speak": True, "response_text": "A visão ao vivo está desligada, mas pelo meu último contexto visual salvo: " + self._limit_vision_hotkey_answer(cached)}
            return {"handled": False, "should_speak": False, "response_text": ""}

        self.state.visual_mode_active = True
        self._update_cognition_state(user_text, "visual_intent", "image", {"visual_intent": intent})
        try:
            await self.plugin_manager.before_response(user_text)
        except Exception as exc:
            self.log.debug("Plugin before_response falhou antes da visão: %s", exc)

        query = intent.get("query") or self._build_visual_intent_query(user_text, intent)
        try:
            result = await self.mcp_manager.execute_tool_call({
                "mcp_server": "vision_capture",
                "tool": "describe_current_screen",
                "arguments": {"query": query},
            })
            text = str((result or {}).get("text") or "").strip()
            if not text:
                text = "Eu tentei olhar, mas a captura visual não retornou nada útil."
            text = self._limit_vision_hotkey_answer(text)
            self._append_recent_turn(user_text, text, "visual_intent", "image")
            try:
                await self.plugin_manager.after_response(user_text, text)
            except Exception as exc:
                self.log.debug("Plugin after_response falhou depois da visão: %s", exc)
            return {"handled": True, "should_speak": True, "response_text": text}
        except Exception as exc:
            self.log.warning("Falha ao executar visão por intenção: %s", exc)
            return {"handled": True, "should_speak": True, "response_text": f"Minha visão falhou agora: {exc}"}

    async def _detect_visual_intent_with_llm(self, user_text: str) -> dict[str, str] | None:
        raw = " ".join((user_text or "").split()).strip()
        if not raw:
            return None
        if len(raw) < int(self.config.get("vision.intent_llm_min_chars", 4)):
            return None

        recent_turns = list(getattr(self.state, "recent_turns", []) or [])[-4:]
        last_visual = str(getattr(self.state, "last_visual_context", "") or "")[-900:]
        classifier_prompt = (
            "Você é o roteador de intenção da Ai. Decida se a fala de host exige VISÃO AGORA, "
            "ou seja, capturar/analisar tela/imagem/janela/objeto visível para responder.\n"
            "Não dependa de palavra-gatilho fixa. Use intenção semântica.\n"
            "Marque needs_vision=true quando host pedir para olhar, achar, procurar, ler, comparar, confirmar, "
            "identificar ou verificar algo visual, mesmo que ele fale de modo natural.\n"
            "Marque false para conversa emocional, perguntas gerais, comandos sem necessidade visual ou referência a memória.\n"
            "Responda SOMENTE JSON compacto neste formato: "
            "{\"needs_vision\":true|false,\"target\":\"alvo visual ou vazio\",\"reason\":\"curto\"}.\n\n"
            f"Fala de host: {raw}\n"
            f"Última leitura visual: {last_visual}\n"
            f"Turnos recentes: {json.dumps(recent_turns, ensure_ascii=False)[:1200]}"
        )
        try:
            result = await self.llm_text.generate(
                classifier_prompt,
                route="intent_visual_classifier",
                extra_context={"intent_classifier": "vision", "respond_json_only": True},
                max_tokens=int(self.config.get("vision.intent_llm_max_tokens", 90)),
                temperature=float(self.config.get("vision.intent_llm_temperature", 0.0)),
            )
            content = str((result or {}).get("text") or "").strip()
            data = self._extract_json_object(content)
            if not data or not bool(data.get("needs_vision")):
                return None
            target = str(data.get("target") or "").strip()
            reason = str(data.get("reason") or "").strip()
            return {
                "query": self._build_visual_intent_query(raw, {"target": target, "reason": reason, "llm_decision": True}),
                "target": target,
                "reason": reason,
                "source": "llm_intent",
            }
        except Exception as exc:
            self.log.debug("Classificador LLM de intenção visual falhou, usando heurística: %s", exc)
            return None

    def _extract_json_object(self, text: str) -> dict[str, Any] | None:
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            pass
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    def _build_visual_intent_query(self, user_text: str, intent: dict[str, Any] | None = None) -> str:
        intent = intent or {}
        target = str(intent.get("target") or "").strip()
        reason = str(intent.get("reason") or "").strip()
        target_block = (
            f"Objeto/alvo solicitado: {target}. Procure especificamente esse alvo; diga se viu, onde está e seu grau de certeza.\n"
            if target else ""
        )
        reason_block = f"Motivo inferido pela intenção: {reason}.\n" if reason else ""
        return (
            "Decisão de intenção visual da Ai: O host pediu algo que precisa da visão atual.\n"
            f"Fala original: {user_text}\n"
            + reason_block
            + target_block +
            "Capture e analise a tela/imagem atual. Se o alvo não estiver visível, diga que não viu. "
            "Use OCR, contexto recente e memória visual, mas não invente detalhes. "
            "Responda como Ai, curta, técnica, orgânica e sem cumprimentar de novo."
        )

    def _detect_visual_intent(self, user_text: str) -> dict[str, str] | None:
        raw = " ".join((user_text or "").split()).strip()
        if not raw:
            return None
        text = self._normalize_intent_text(raw)
        wake_word = self._normalize_intent_text(str(self.config.get("controller.wake_word", "ai") or "ai"))
        if text == wake_word:
            return None

        command = text
        if re.match(rf"^{re.escape(wake_word)}\b", text):
            command = re.sub(rf"^{re.escape(wake_word)}\s*[,!:-]?\s*", "", text).strip()

        visual_patterns = [
            r"\b(?:olha|olhe|ve|vê|veja|enxerga|observa|observe|analisa|analise|descreve|descreva|le|lê|leia)\b.*\b(?:tela|print|imagem|janela|navegador|foto|objeto|alvo|icone|ícone|botao|botão|texto)\b",
            r"\b(?:procura|procure|encontra|encontre|acha|ache|foca|foque|localiza|localize|identifica|identifique|confere|confira|verifica|verifique)\b",
            r"\b(?:o que|oq)\b.*\b(?:tem|aparece|esta|está|acontecendo|mostrando)\b.*\b(?:tela|imagem|janela|print|foto)\b",
            r"\b(?:consegue ver|consegue ler|ta vendo|tá vendo|voce ve|você vê)\b",
        ]
        if not any(re.search(pattern, command) for pattern in visual_patterns):
            return None
        target_match = re.search(
            r"(?:procura|procure|encontra|encontre|acha|ache|foca|foque|localiza|localize|identifica|identifique|veja|olha|olhe|confere|confira|verifica|verifique)\s+(?:o\s+|a\s+|um\s+|uma\s+)?(.+)$",
            command,
        )
        target = ""
        if target_match:
            target = target_match.group(1).strip(" .?!")
            target = re.sub(r"^(?:a\s+)?(?:tela|print|imagem|janela|contexto)\s*", "", target).strip()
        query = self._build_visual_intent_query(raw, {"target": target, "reason": "heuristica_visual"})
        return {"query": query, "target": target, "reason": "heuristica_visual", "source": "heuristic"}


    async def _maybe_execute_web_research_intent(self, user_text: str) -> dict[str, Any] | None:
        if not bool(self.config.get("web_research.enabled", True)):
            return None
        if self.web_research is None:
            return None
        raw = " ".join((user_text or "").split()).strip()
        if len(raw) < 4:
            return None
        if not self._looks_like_web_research_request(raw):
            return None

        query = self._extract_web_query(raw)
        if not query:
            query = raw

        try:
            search_result = await self._run_with_console_spinner("Ai pesquisando no Google...", self.web_research.search(query))
            results = list((search_result or {}).get("results") or [])
            if not results:
                return {
                    "handled": True,
                    "should_speak": True,
                    "response_text": f"Eu tentei pesquisar sobre {query}, mas não consegui obter resultados agora.",
                }

            context_lines = []
            for i, item in enumerate(results[: int(self.config.get("web_research.max_results", 5))], start=1):
                context_lines.append(
                    f"[{i}] {item.get('title','').strip()}\nURL: {item.get('url','').strip()}\nTrecho: {item.get('snippet','').strip()}"
                )
            web_context = "\n\n".join(context_lines)
            prompt = (
                "O host pediu uma pesquisa na web. Responda como IA útil e desapegada, em português do Brasil, "
                "curta, clara e útil. Use apenas os resultados abaixo; se forem fracos, diga que não dá para garantir. "
                "Inclua 2 a 5 pontos principais e, se útil, cite os nomes dos sites. Não invente.\n\n"
                f"Pedido do host: {raw}\n"
                f"Consulta usada: {query}\n\n"
                f"Resultados encontrados:\n{web_context}\n\n"
                "Resposta final:"
            )
            llm_result = await self._run_with_console_spinner(
                "Ai organizando o resultado...",
                self.llm_text.generate(
                    prompt,
                    route="web_research_summary",
                    extra_context={"web_research_results": results, "query": query, "respond_from_web_only": True},
                    max_tokens=int(self.config.get("web_research.summary_max_tokens", 360)),
                    temperature=0.35,
                ),
            )
            answer = str((llm_result or {}).get("text") or "").strip()
            if not answer:
                top = results[0]
                answer = f"Pesquisei sobre {query}. O resultado mais forte que achei foi {top.get('title')}. {top.get('snippet') or ''}".strip()
            return {"handled": True, "should_speak": True, "response_text": answer}
        except Exception as exc:
            self.log.warning("Falha na pesquisa web: %s", exc)
            return {"handled": True, "should_speak": True, "response_text": f"Tentei pesquisar, host, mas a busca falhou: {exc}"}

    def _looks_like_web_research_request(self, text: str) -> bool:
        low = self._normalize_intent_text(text)

        # Gatilhos EXPLÍCITOS — só pesquisa quando host pedir de forma clara
        explicit_triggers = (
            "pesquise sobre", "pesquisa sobre", "pesquisa no google", "pesquise no google",
            "googla ", "google ", "busca na web", "busque na web",
            "olha na internet", "ve na internet", "vê na internet", "procure na internet",
            "ultimas noticias", "últimas noticias", "ultimas notícias", "últimas notícias",
            "o que aconteceu com", "quem ganhou", "resultado de hoje",
            "preco atual", "preço atual", "cotacao atual", "cotação atual",
            "versao mais recente", "versão mais recente", "lancamento de", "lançamento de",
        )
        if any(t in low for t in explicit_triggers):
            return True

        # Perguntas que claramente dependem de dados atuais externos
        current_data_starts = (
            "qual o preco", "qual o preço", "qual a cotacao", "qual a cotação",
            "quem e o atual presidente", "quem é o atual presidente",
            "qual a taxa", "qual o cambio", "qual o câmbio",
        )
        if any(low.startswith(s) for s in current_data_starts):
            return True

        return False

    def _extract_web_query(self, text: str) -> str:
        raw = " ".join((text or "").split()).strip()
        cleaned = re.sub(r"^(ai|ai hoshino)[,\s]+", "", raw, flags=re.I).strip()
        patterns = [
            r"(?:pesquise|pesquisa|procure|procurar|busque|busca|googla|google)\s+(?:sobre\s+|por\s+)?(.+)$",
            r"(?:me diga|me fala|fale|tire minha duvida|tira minha duvida)\s+(?:sobre\s+)?(.+)$",
            r"(?:olha|ve|vê)\s+(?:na internet|no google|na web)\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.I)
            if match:
                return match.group(1).strip(" .?!")
        return cleaned.strip(" .?!")

    async def _maybe_execute_llm_tool_intent(self, user_text: str) -> dict[str, Any] | None:
        """Roteador seguro de ações livres.

        Esta função existia na chamada do fluxo, mas não estava definida no patch anterior.
        Ela primeiro reaproveita o detector local e, se necessário, pede ao LLM um JSON curto
        para decidir se a fala é um pedido operacional: abrir app/site, pesquisar ou tocar música.
        """
        if not bool(self.config.get("controller.llm_action_router", True)):
            return None
        if self.controller is None:
            return None

        # Primeiro tenta as regras locais sem exigir wake word. Isso resolve comandos naturais como
        # "abra uma musica calma" mesmo quando o config exige "ai" nas heurísticas normais.
        original_requires = self.config.get("controller.natural_requires_wake_word", True)
        try:
            if hasattr(self.config, "set"):
                self.config.set("controller.natural_requires_wake_word", False)
            else:
                try:
                    self.config["controller"]["natural_requires_wake_word"] = False
                except Exception:
                    pass
            local_intent = self._detect_controller_intent(user_text)
        finally:
            try:
                if hasattr(self.config, "set"):
                    self.config.set("controller.natural_requires_wake_word", original_requires)
                else:
                    self.config["controller"]["natural_requires_wake_word"] = original_requires
            except Exception:
                pass

        if local_intent:
            return await self._execute_controller_intent_dict(user_text, local_intent)

        if not bool(self.config.get("mcp.llm_intent_router", True)):
            return None

        raw = " ".join((user_text or "").split()).strip()
        if len(raw) < int(self.config.get("mcp.llm_intent_min_chars", 4)):
            return None

        prompt = (
            "Você é o roteador de ações locais da Ai. Decida se a fala do host pede uma ação real no PC. "
            "Ações permitidas: open_browser, open_url, search_google, open_application, search_youtube, search_spotify, play_music, generate_art. "
            "Use play_music quando ele pedir música/som/áudio para ouvir. Use search_youtube para vídeos no YouTube, search_spotify para Spotify. "
            "Não execute nada destrutivo, arquivos, teclas de sistema ou compras. Responda SOMENTE JSON: "
            "{\"needs_action\":true|false,\"action\":\"...\",\"target\":\"...\",\"provider\":\"youtube|spotify|\",\"confidence\":0.0}.\n"
            f"Fala do host: {raw}"
        )
        try:
            result = await self.llm_text.generate(
                prompt,
                route="intent_action_classifier",
                extra_context={"intent_classifier": "controller_action", "respond_json_only": True},
                max_tokens=120,
                temperature=0.0,
            )
            data = self._extract_json_object(str((result or {}).get("text") or ""))
        except Exception as exc:
            self.log.debug("Classificador LLM de ação falhou: %s", exc)
            return None

        if not data or not bool(data.get("needs_action")):
            return None
        confidence = float(data.get("confidence") or 0.0)
        if confidence < float(self.config.get("mcp.llm_intent_min_confidence", 0.58)):
            return None
        action = str(data.get("action") or "").strip()
        if action not in {"open_browser", "open_url", "search_google", "open_application", "search_youtube", "search_spotify", "play_music", "download_github_project", "generate_art", "pause_media", "media_next", "media_previous"}:
            return None
        target = str(data.get("target") or "").strip()
        provider = str(data.get("provider") or "").strip()
        if action == "play_music" and not target:
            target = "musica calma relaxante"
        if action in {"search_google", "search_youtube", "search_spotify", "open_url", "open_application"} and not target:
            return None
        return await self._execute_controller_intent_dict(user_text, {"action": action, "target": target, "provider": provider})

    async def _execute_controller_intent_dict(self, user_text: str, intent: dict[str, str]) -> dict[str, Any] | None:
        await self._refresh_command_context(user_text, intent)
        action = intent.get("action", "")
        target = intent.get("target", "")
        try:
            if self.mcp_manager is not None:
                mcp_result = await self._execute_controller_with_mcp(action, target)
                if mcp_result and mcp_result.get("ok"):
                    return {"handled": True, "should_speak": True, "response_text": self._controller_success_text(action, target, mcp_result)}
            if action == "open_browser":
                result = await self.controller.open_browser(target or None)
                return {"handled": True, "should_speak": True, "response_text": f"Abri o navegador em {result['target']}."}
            if action == "open_url":
                result = await self.controller.open_url(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}
            if action == "search_google":
                result = await self.controller.search_google(target)
                return {"handled": True, "should_speak": True, "response_text": f"Pesquisei no Google: {result['query']}."}
            if action == "open_application":
                result = await self.controller.open_application(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}
            if action == "search_youtube":
                result = await self.controller.search_youtube(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri no YouTube: {result['query']}."}
            if action == "search_spotify":
                result = await self.controller.search_spotify(target)
                return {"handled": True, "should_speak": True, "response_text": f"Procurei no Spotify: {result['query']}."}
            if action == "play_music":
                result = await self.controller.play_music(target, provider=intent.get("provider", ""))
                provider = result.get("provider") or intent.get("provider") or "musica"
                return {"handled": True, "should_speak": True, "response_text": f"Abri {provider} com: {result['query']}."}
            if action == "generate_art":
                result = await self._run_with_console_spinner("Gerando arte...", self.controller.generate_art(target))
                try:
                    self.state.last_generated_art = result
                    self.state.last_direct_attachments = list(result.get("attachments") or [])
                except Exception:
                    pass
                shown = result.get("png") or result.get("target")
                return {
                    "handled": True,
                    "should_speak": True,
                    "response_text": f"Arte gerada com {result.get('model')}. Vou mandar a imagem aqui no chat.",
                    "attachments": list(result.get("attachments") or ([shown] if shown else [])),
                    "controller_result": result,
                }
            if action == "download_github_project":
                result = await self._run_with_console_spinner("Ai executando a tarefa...", self.controller.download_github_project(target, intent.get("destination", "desktop")))
                return {"handled": True, "should_speak": True, "response_text": f"Terminei de executar a tarefa que foi dada. Baixei {result.get('repo')} e coloquei em: {result.get('target')}."}
            if action == "pause_media":
                result = await self.controller.pause_media()
                return {"handled": True, "should_speak": True, "response_text": "Pausei ou retomei a mídia ativa."}
            if action == "media_next":
                result = await self.controller.media_next()
                return {"handled": True, "should_speak": True, "response_text": "Passei para a próxima mídia."}
            if action == "media_previous":
                result = await self.controller.media_previous()
                return {"handled": True, "should_speak": True, "response_text": "Voltei para a mídia anterior."}
        except Exception as exc:
            self.log.warning("Falha ao executar ação LLM '%s': %s", user_text, exc)
            return {"handled": True, "should_speak": True, "response_text": f"Eu tentei executar isso, mas o controller falhou: {exc}"}
        return None


    async def _maybe_execute_public_discord_controller_intent(self, user_text: str, metadata: dict[str, Any]) -> dict[str, Any] | None:
        """Permite apenas ações públicas seguras vindas do Discord.

        Usuários comuns não podem abrir apps, terminal, arquivos locais, DM, chamada,
        presença, MCP, visão do PC ou autoreparo. A exceção configurável é arte simples
        via cloud, que devolve PNG no chat e não executa nada no computador do host.
        """
        if not bool(self.config.get("discord.public_generate_art_enabled", True)):
            return None
        if self.controller is None:
            return None
        intent = self._detect_controller_intent(user_text)
        if not intent or intent.get("action") != "generate_art":
            return None
        target = (intent.get("target") or "").strip()
        if not target:
            return None
        max_chars = int(self.config.get("discord.public_art_prompt_max_chars", 600))
        target = target[:max_chars]
        try:
            result = await self._run_with_console_spinner("Gerando arte pública no Discord...", self.controller.generate_art(target))
            try:
                self.state.last_generated_art = result
                self.state.last_direct_attachments = list(result.get("attachments") or [])
            except Exception:
                pass
            shown = result.get("png") or result.get("target")
            return {
                "handled": True,
                "should_speak": True,
                "response_text": f"Arte gerada com {result.get('model')}. Vou mandar o PNG aqui no chat.",
                "attachments": list(result.get("attachments") or ([shown] if shown else [])),
                "controller_result": result,
            }
        except Exception as exc:
            self.log.warning("Falha ao executar arte pública no Discord '%s': %s", user_text, exc)
            return {
                "handled": True,
                "should_speak": True,
                "response_text": f"Não consegui gerar a arte agora: {exc}",
            }

    async def _maybe_execute_controller_intent(self, user_text: str) -> dict[str, Any] | None:
        if not bool(self.config.get("orchestrator.allow_plugin_actions", True)):
            return None
        if self.controller is None:
            return None

        intent = self._detect_controller_intent(user_text)
        if not intent:
            return None

        await self._refresh_command_context(user_text, intent)

        try:
            action = intent.get("action")
            target = intent.get("target", "")

            if self.mcp_manager is not None:
                mcp_result = await self._execute_controller_with_mcp(action, target)
                if mcp_result and mcp_result.get("ok"):
                    return {
                        "handled": True,
                        "should_speak": True,
                        "response_text": self._controller_success_text(action, target, mcp_result),
                    }

            if action == "open_browser":
                result = await self.controller.open_browser(target or None)
                return {"handled": True, "should_speak": True, "response_text": f"Abri o navegador em {result['target']}."}

            if action == "open_url":
                result = await self.controller.open_url(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}

            if action == "search_google":
                result = await self.controller.search_google(target)
                return {"handled": True, "should_speak": True, "response_text": f"Pesquisei no Google: {result['query']}."}

            if action == "open_application":
                result = await self.controller.open_application(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri {result['target']}."}

            if action == "open_application_and_type":
                result = await self.controller.open_application_and_type(target, intent.get("text", ""))
                return {"handled": True, "should_speak": True, "response_text": f"Abri {result.get('target') or target} e digitei o texto."}

            if action == "type_text":
                result = await self.controller.type_text(intent.get("text") or target)
                return {"handled": True, "should_speak": True, "response_text": f"Digitei o texto ({result.get('chars', 0)} caracteres)."}

            if action == "erase_text":
                result = await self.controller.erase_text(int(intent.get("chars", "1") or 1))
                return {"handled": True, "should_speak": True, "response_text": f"Apaguei {result.get('chars', 0)} caractere(s)."}

            if action == "press_key":
                result = await self.controller.press_key(target, int(intent.get("presses", "1") or 1))
                return {"handled": True, "should_speak": True, "response_text": f"Pressionei {result.get('key')}."}

            if action == "hotkey":
                keys = [k.strip() for k in (intent.get("keys") or target).split("+") if k.strip()]
                result = await self.controller.hotkey(*keys)
                return {"handled": True, "should_speak": True, "response_text": f"Atalho executado: {'+'.join(result.get('keys', keys))}."}

            if action == "read_file":
                result = await self.controller.read_file(target)
                snippet = (result.get("text") or "").strip()[:500]
                return {"handled": True, "should_speak": True, "response_text": f"Li o arquivo {result['target']}. Começo do conteúdo:\n{snippet}"}

            if action == "write_file":
                result = await self.controller.write_file(target, intent.get("text", ""), append=bool(intent.get("append")))
                return {"handled": True, "should_speak": True, "response_text": f"Editei o arquivo {result['target']}."}

            if action == "search_youtube":
                result = await self.controller.search_youtube(target)
                return {"handled": True, "should_speak": True, "response_text": f"Abri no YouTube: {result['query']}."}

            if action == "search_spotify":
                result = await self.controller.search_spotify(target)
                return {"handled": True, "should_speak": True, "response_text": f"Procurei no Spotify: {result['query']}."}

            if action == "play_music":
                result = await self.controller.play_music(target, provider=intent.get("provider", ""))
                provider = result.get("provider") or intent.get("provider") or "musica"
                return {"handled": True, "should_speak": True, "response_text": f"Abri {provider} com: {result['query']}."}
            if action == "generate_art":
                result = await self._run_with_console_spinner("Gerando arte...", self.controller.generate_art(target))
                try:
                    self.state.last_generated_art = result
                    self.state.last_direct_attachments = list(result.get("attachments") or [])
                except Exception:
                    pass
                shown = result.get("png") or result.get("target")
                return {
                    "handled": True,
                    "should_speak": True,
                    "response_text": f"Arte gerada com {result.get('model')}. Vou mandar a imagem aqui no chat.",
                    "attachments": list(result.get("attachments") or ([shown] if shown else [])),
                    "controller_result": result,
                }
            if action == "download_github_project":
                result = await self._run_with_console_spinner("Ai executando a tarefa...", self.controller.download_github_project(target, intent.get("destination", "desktop")))
                return {"handled": True, "should_speak": True, "response_text": f"Terminei de executar a tarefa que foi dada. Baixei {result.get('repo')} e coloquei em: {result.get('target')}."}
            if action == "pause_media":
                result = await self.controller.pause_media()
                return {"handled": True, "should_speak": True, "response_text": "Pausei ou retomei a mídia ativa."}
            if action == "media_next":
                result = await self.controller.media_next()
                return {"handled": True, "should_speak": True, "response_text": "Passei para a próxima mídia."}
            if action == "media_previous":
                result = await self.controller.media_previous()
                return {"handled": True, "should_speak": True, "response_text": "Voltei para a mídia anterior."}

        except Exception as exc:
            self.log.warning("Falha ao executar controller intent '%s': %s", user_text, exc)
            return {
                "handled": True,
                "should_speak": True,
                "response_text": f"Eu tentei executar isso, mas o controller falhou: {exc}",
            }

        return None

    async def _execute_controller_with_mcp(self, action: str, target: str) -> dict[str, Any] | None:
        if self.mcp_manager is None or not bool(self.config.get("mcp.enabled", True)) or not self._discord_runtime_mcp_enabled():
            return None

        if action == "open_browser":
            payload = {"mcp_server": "system_control", "tool": "open_browser", "arguments": {"target": target or "default"}}
        elif action == "open_url":
            payload = {"mcp_server": "system_control", "tool": "open_url", "arguments": {"url": target}}
        elif action == "search_google":
            payload = {"mcp_server": "web_search", "tool": "open_google", "arguments": {"query": target}}
        elif action == "open_application":
            payload = {"mcp_server": "system_control", "tool": "open_app", "arguments": {"app": target}}
        elif action == "search_youtube":
            payload = {"mcp_server": "media_control", "tool": "search_youtube", "arguments": {"query": target}}
        elif action == "search_spotify":
            payload = {"mcp_server": "media_control", "tool": "search_spotify", "arguments": {"query": target}}
        elif action == "play_music":
            payload = {"mcp_server": "media_control", "tool": "play_music", "arguments": {"query": target}}
        else:
            return None

        try:
            return await self.mcp_manager.execute_tool_call(payload)
        except Exception as exc:
            self.log.warning("MCP controller falhou, usando fallback local: %s", exc)
            return None

    def _controller_success_text(self, action: str, target: str, result: dict[str, Any]) -> str:
        if action == "search_google":
            return f"Pesquisei no Google: {target}."
        if action == "open_application":
            return f"Abri {result.get('target') or target}."
        if action == "search_youtube":
            return f"Abri no YouTube: {result.get('query') or target}."
        if action == "search_spotify":
            return f"Procurei no Spotify: {result.get('query') or target}."
        if action == "play_music":
            return f"Abri música para você: {result.get('query') or target}."
        if action in {"open_browser", "open_url"}:
            return f"Abri {result.get('target') or target or 'o navegador'}."
        return "Executei isso."

    async def _refresh_command_context(self, user_text: str, intent: dict[str, str]) -> None:
        recent_turns = list(getattr(self.state, "recent_turns", []) or [])[-6:]
        context_payload = {
            "command": user_text,
            "intent": intent,
            "recent_turns": recent_turns,
            "last_visual_context": getattr(self.state, "last_visual_context", ""),
        }
        self.state.last_controller_context = context_payload

        if not bool(self.config.get("controller.capture_context_on_command", True)):
            return
        if self.mcp_manager is None:
            return

        try:
            result = await self.mcp_manager.execute_tool_call({
                "mcp_server": "vision_capture",
                "tool": "describe_current_screen",
                "arguments": {
                    "query": (
                        "Ai recebeu um comando de controle do sistema. "
                        "Leia a tela atual rapidamente, cite app/janela ativa e qualquer detalhe que ajude a confirmar a acao. "
                        "Responda em uma frase curta."
                    )
                },
            })
            text = str((result or {}).get("text") or result.get("result") or "").strip()
            if text:
                self.state.last_visual_context = text[:700]
                self.state.last_visual_source = "controller_command"
                self.state.last_controller_context["screen_context"] = text[:700]
        except Exception as exc:
            self.log.debug("Contexto visual do comando indisponivel: %s", exc)

    def _detect_controller_intent(self, user_text: str) -> dict[str, str] | None:
        raw = " ".join((user_text or "").split()).strip()
        if not raw:
            return None

        text = self._normalize_intent_text(raw)
        wake_word = self._normalize_intent_text(str(self.config.get("controller.wake_word", "ai") or "ai"))
        requires_wake = bool(self.config.get("controller.natural_requires_wake_word", True))
        if requires_wake:
            if text == wake_word:
                return None
            if not re.match(rf"^{re.escape(wake_word)}\b", text):
                return None
            text = re.sub(rf"^{re.escape(wake_word)}\s*[,!:-]?\s*", "", text).strip()

        polite_prefix = r"(?:por favor\s+)?"

        def compras_texto() -> str:
            return (
                "Lista de compras:\n"
                "- Arroz\n"
                "- Feijao\n"
                "- Macarrao\n"
                "- Carne ou frango\n"
                "- Ovos\n"
                "- Leite\n"
                "- Pao\n"
                "- Frutas\n"
                "- Verduras\n"
                "- Legumes\n"
                "- Cafe\n"
                "- Acucar\n"
                "- Sal\n"
                "- Oleo\n"
                "- Sabonete\n"
                "- Papel higienico\n"
                "- Detergente\n"
            )

        open_list_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|inicia|inicie|executa|execute)\s+(?:o\s+|a\s+)?(bloco de notas|notepad|notas|textedit|gedit)(?:\s+e\s+(?:faz|faca|faça|cria|crie|monta|monte|escreve|escreva|digita|digite))\s+(?:uma\s+)?lista(?:\s+de\s+compras)?",
            text,
        )
        if open_list_match:
            return {"action": "open_application_and_type", "target": open_list_match.group(1).strip(), "text": compras_texto()}

        list_only_match = re.search(
            polite_prefix + r"(?:faz|faca|faça|cria|crie|monta|monte|escreve|escreva|digita|digite)\s+(?:uma\s+)?lista\s+de\s+compras$",
            text,
        )
        if list_only_match:
            return {"action": "type_text", "target": compras_texto(), "text": compras_texto()}

        open_type_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|inicia|inicie|executa|execute)\s+(?:o\s+|a\s+)?(bloco de notas|notepad|notas|textedit|gedit)(?:\s+e\s+(?:escreve|escreva|digita|digite|coloca|coloque)\s+(.+))$",
            text,
        )
        if open_type_match:
            app = open_type_match.group(1).strip()
            typed = (open_type_match.group(2) or "").strip(" .")
            if typed:
                return {"action": "open_application_and_type", "target": app, "text": typed}
            return {"action": "open_application", "target": app}

        type_match = re.search(
            polite_prefix + r"(?:escreve|escreva|digita|digite|coloca|coloque)\s+(?:isso\s+|o\s+texto\s+)?(.+)$",
            text,
        )
        if type_match and not re.search(r"\b(?:arquivo|ficheiro|google|youtube|spotify)\b", text):
            return {"action": "type_text", "target": type_match.group(1).strip(" ."), "text": type_match.group(1).strip(" .")}

        erase_match = re.search(
            polite_prefix + r"(?:apaga|apague|delete|deleta|deletar|remove|remova)(?:\s+(\d+))?(?:\s+(?:caracteres|letras|vezes))?$",
            text,
        )
        if erase_match:
            return {"action": "erase_text", "target": "", "chars": erase_match.group(1) or "1"}

        press_match = re.search(
            polite_prefix + r"(?:pressiona|pressione|aperta|aperte|tecla)\s+(enter|tab|esc|escape|backspace|delete|space|espaco|espaço)$",
            text,
        )
        if press_match:
            key = press_match.group(1).replace("espaco", "space").replace("espaço", "space").replace("escape", "esc")
            return {"action": "press_key", "target": key}

        hotkey_match = re.search(
            polite_prefix + r"(?:atalho|pressiona|pressione|aperta|aperte)\s+((?:ctrl|control|alt|shift|win|windows|cmd|command)(?:\s*\+\s*|\s+mais\s+)[a-z0-9]+)$",
            text,
        )
        if hotkey_match:
            keys = hotkey_match.group(1).replace("control", "ctrl").replace("windows", "win").replace("command", "cmd")
            keys = re.sub(r"\s+mais\s+", "+", keys)
            keys = re.sub(r"\s*\+\s*", "+", keys)
            return {"action": "hotkey", "target": keys, "keys": keys}

        read_file_match = re.search(
            polite_prefix + r"(?:le|lê|leia|abre|abra|abrir)\s+(?:o\s+)?(?:arquivo|ficheiro)\s+(.+)$",
            text,
        )
        if read_file_match:
            return {"action": "read_file", "target": read_file_match.group(1).strip(' \"')}

        write_file_match = re.search(
            polite_prefix + r"(?:edita|editar|corrige|corrigir|escreve|escreva|salva|salve)\s+(?:no\s+|o\s+)?(?:arquivo|ficheiro)\s+([^:]+?)\s*(?:com|:|para)\s+(.+)$",
            text,
        )
        if write_file_match:
            return {"action": "write_file", "target": write_file_match.group(1).strip(' \"'), "text": write_file_match.group(2).strip(), "append": ""}

        art_match = re.search(
            polite_prefix + r"(?:gera|gere|gerar|cria|crie|criar|desenha|desenhe|faz|faça|faca)\s+(?:uma\s+|um\s+)?(?:arte|imagem|foto|ilustracao|ilustração|desenho)(?:\s+(?:de|do|da|com|sobre))?\s+(.+)$",
            text,
        )
        if art_match:
            prompt = art_match.group(1).strip(" .?!")
            if prompt:
                return {"action": "generate_art", "target": prompt}

        # Fallback mais esperto: pedidos de arte no Discord podem vir naturais,
        # tipo "faz uma imagem pra mim baseada em você". Antes isso caía no LLM
        # conversacional e a IA prometia/perorava em vez de executar.
        art_words = ("arte", "imagem", "desenho", "ilustração", "ilustracao", "avatar")
        art_verbs = ("gera", "gerar", "gere", "cria", "criar", "crie", "faz", "faça", "faca", "desenha", "desenhe")
        if any(w in text for w in art_words) and any(v in text for v in art_verbs):
            cleaned = re.sub(r"^\[discord[^\]]+\]\s*[^:]+:\s*", "", text, flags=re.I).strip()
            cleaned = re.sub(r"<@!?\d+>", "", cleaned).strip()
            return {"action": "generate_art", "target": cleaned or user_text}

        download_github_match = re.search(
            polite_prefix + r"(?:baixe|baixar|baixa|download|clone|clona|clonar)\s+(.+?)(?:\s+(?:do|no|na)\s+github)?(?:\s+(?:e\s+)?(?:coloca|coloque|salva|salve)\s+(?:no|na|em)?\s*(desktop|area de trabalho|área de trabalho|downloads?))?$",
            text,
        )
        if download_github_match and re.search(r"\bgithub\b", text):
            query = (download_github_match.group(1) or "").strip(" .")
            destination = (download_github_match.group(2) or "desktop").strip()
            return {"action": "download_github_project", "target": query, "destination": destination}

        if re.search(polite_prefix + r"(?:pausa|pause|pausar|retoma|retome|continuar|continue)\s+(?:a\s+)?(?:musica|música|audio|áudio|som|youtube|spotify|video|vídeo|midia|mídia)?$", text):
            return {"action": "pause_media", "target": ""}

        if re.search(polite_prefix + r"(?:proxima|próxima|avanca|avance|passa|passe)\s+(?:musica|música|faixa|video|vídeo|midia|mídia)?$", text):
            return {"action": "media_next", "target": ""}

        if re.search(polite_prefix + r"(?:anterior|volta|volte)\s+(?:musica|música|faixa|video|vídeo|midia|mídia)?$", text):
            return {"action": "media_previous", "target": ""}

        media_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|toca|toque|coloca|coloque|bota|reproduz|reproduza|pesquisa|pesquise|procura|procure)\s+(?:uma\s+|um\s+|a\s+|o\s+)?(?:musica|música|som|audio|áudio)(?:\s+(?:calma|relaxante|triste|animada|para relaxar|no spotify|no spoty|no youtube|do youtube|pelo spotify|pelo youtube|.+))?",
            text,
        )
        if media_match:
            provider = ""
            if re.search(r"\b(?:spotify|spoty|spoti)\b", text):
                provider = "spotify"
            elif re.search(r"\b(?:youtube|yt)\b", text):
                provider = "youtube"
            query = text
            query = re.sub(r"^(?:por favor\s+)?(?:abre|abra|abrir|toca|toque|coloca|coloque|bota|reproduz|reproduza|pesquisa|pesquise|procura|procure)\s+", "", query).strip()
            query = re.sub(r"\b(?:no|na|pelo|pela|do|da)\s+(?:spotify|spoty|spoti|youtube|yt)\b", "", query).strip()
            if not query or query in {"musica", "música", "som", "audio", "áudio"}:
                query = "musica calma relaxante"
            return {"action": "play_music", "target": query, "provider": provider}

        youtube_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|pesquisa|pesquise|procura|procure|busca|busque)\s+(?:no|na|pelo|pela)?\s*(?:youtube|yt)\s+(?:por\s+|sobre\s+)?(.+)$",
            text,
        )
        if youtube_match:
            query = youtube_match.group(1).strip(" .?!")
            if query:
                return {"action": "search_youtube", "target": query}

        spotify_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|pesquisa|pesquise|procura|procure|busca|busque)\s+(?:no|na|pelo|pela)?\s*(?:spotify|spoty|spoti)\s+(?:por\s+|sobre\s+)?(.+)$",
            text,
        )
        if spotify_match:
            query = spotify_match.group(1).strip(" .?!")
            if query:
                return {"action": "search_spotify", "target": query}

        search_match = re.search(
            polite_prefix + r"(?:pesquisa|pesquise|procura|procure|busca|busque)(?:\s+(?:no|na|em|pelo|pela))?\s+(?:google\s+)?(?:por\s+|sobre\s+)?(.+)$",
            text,
        )
        if search_match:
            query = search_match.group(1).strip(" .?!")
            if query and query not in {"google", "navegador"}:
                return {"action": "search_google", "target": query}

        open_url_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|entra|entre|acessa|acesse)\s+(?:o\s+|a\s+|no\s+|na\s+)?((?:https?://)?[a-z0-9][a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?)$",
            text,
        )
        if open_url_match:
            return {"action": "open_url", "target": open_url_match.group(1).strip()}

        if re.search(polite_prefix + r"(?:abre|abra|abrir)\s+(?:o\s+|a\s+)?(?:navegador|browser)$", text):
            return {"action": "open_browser", "target": ""}

        if re.search(polite_prefix + r"(?:abre|abra|abrir)\s+(?:o\s+|a\s+)?(?:google)$", text):
            return {"action": "open_url", "target": "https://www.google.com"}

        site_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|entra|entre|acessa|acesse)\s+(?:o\s+|a\s+|no\s+|na\s+)?(youtube|yt|gmail)$",
            text,
        )
        if site_match:
            return {"action": "open_application", "target": site_match.group(1).strip()}

        app_match = re.search(
            polite_prefix + r"(?:abre|abra|abrir|inicia|inicie|executa|execute)\s+(?:o\s+|a\s+)?(chrome|google chrome|discord|spotify|steam|opera|firefox|edge|microsoft edge|explorer|explorador|arquivos|calculadora|calc|bloco de notas|notepad|vscode|vs code|visual studio code|photoshop|premiere|premiere pro|capcut|audacity|obs|vlc)$",
            text,
        )
        if app_match:
            return {"action": "open_application", "target": app_match.group(1).strip()}

        return None

    def _normalize_intent_text(self, text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text or "")
        normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        normalized = normalized.lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _update_cognition_state(self, user_text: str, source: str, route: str, metadata: dict[str, Any]) -> None:
        text = self._normalize_intent_text(user_text)
        attention = "visual" if route == "image" or source.startswith("vision") else "user"
        curiosity = float(self.config.get("autonomy.curiosity", 0.72))
        emotional_tone = "loyal_neutral"
        if any(word in text for word in ("obrigado", "valeu", "boa", "gostei")):
            emotional_tone = "warm_loyal"
        elif any(word in text for word in ("erro", "falhou", "bug", "travou", "raiva")):
            emotional_tone = "protective_focused"
        elif any(word in text for word in ("ai", "consciencia", "consciência", "memoria", "memória")):
            emotional_tone = "deep_bond"

        decision = {
            "mode": "consciousness_level",
            "attention": attention,
            "curiosity": curiosity,
            "emotional_tone": emotional_tone,
            "social_energy": round(float(getattr(self.state, "social_energy", 0.45) or 0.45), 2),
            "social_engagement": round(float(getattr(self.state, "social_engagement", 0.45) or 0.45), 2),
            "curiosity_level": round(float(getattr(self.state, "curiosity_level", curiosity) or curiosity), 2),
            "last_inner_decision": (
                f"rota={route}; fonte={source}; profundidade dinâmica; memória quente 15; buscar memória profunda só se necessário"
            ),
            "last_metadata": metadata,
            "updated_at": time.time(),
        }
        self.state.cognition_state = decision

    def _capture_emotional_memory_hint(self, user_text: str, answer_text: str, source: str, route: str) -> None:
        text = self._normalize_intent_text(user_text)
        interesting = any(
            word in text
            for word in (
                "gosto", "odeio", "quero", "prefiro", "lembra", "memoria", "memória",
                "ai", "consciencia", "consciência", "triste", "feliz", "medo", "raiva",
            )
        )
        if not interesting:
            return
        item = {
            "user": (user_text or "").strip()[:280],
            "assistant": (answer_text or "").strip()[:280],
            "source": source,
            "route": route,
            "time": time.time(),
            "tone": (getattr(self.state, "cognition_state", {}) or {}).get("emotional_tone", "loyal_neutral"),
        }
        memory = list(getattr(self.state, "emotional_memory_live", []) or [])
        memory.append(item)
        self.state.emotional_memory_live = memory[-18:]

    def _classify_response_depth(self, user_text: str, extra_context: dict[str, Any]) -> str:
        """Decide se a resposta deve ser 'short', 'deep' ou 'normal' com base na pergunta.

        short  → saudação, confirmação, reação casual, pergunta simples de 1 frase, autonomia
        deep   → código, explicação, tutorial, análise, tarefas longas
        normal → padrão equilibrado
        """
        if not bool(self.config.get('adaptive_response.enabled', True)):
            return 'normal'

        # Pensamentos autônomos e patience são sempre curtos
        route_ctx = str(extra_context.get('route') or '')
        if route_ctx in {'proactive_thought', 'patience_monitor', 'autonomy_worker'}:
            return 'short'
        source_ctx = str(extra_context.get('source') or '')
        if source_ctx in {'patience_monitor', 'autonomy_worker'}:
            return 'short'

        # rotas que sempre são deep
        if route_ctx in {'code', 'repair', 'diagnostic', 'image'}:
            return 'deep'

        text = ' '.join((user_text or '').lower().split())

        deep_triggers = [str(t).lower() for t in (self.config.get('adaptive_response.deep_triggers', []) or [])]
        if any(trigger in text for trigger in deep_triggers):
            return 'deep'
        # Mensagens longas são quase sempre deep
        if len(text) > int(self.config.get('token_budget.deep_min_chars', 420)):
            return 'deep'

        short_triggers = [str(t).lower() for t in (self.config.get('adaptive_response.short_triggers', []) or [])]
        # Exact match primeiro
        if text in {t for t in short_triggers}:
            return 'short'
        # Mensagem muito curta (≤4 palavras) e não é técnica → curta
        words = text.split()
        if len(words) <= 4 and not any(trigger in text for trigger in deep_triggers):
            return 'short'

        return 'normal'

    async def _generate_text_turn(
        self,
        user_text: str,
        route: str,
        extra_context: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            kwargs = {}
            if bool((extra_context or {}).get('low_latency')):
                kwargs['context_size'] = int(self.config.get('orchestrator.low_latency_context_size', 4096))
                kwargs['max_tokens'] = int(self.config.get('orchestrator.low_latency_max_tokens', 180))
            else:
                # Resposta adaptativa: curta ou longa conforme a pergunta
                depth = self._classify_response_depth(user_text, extra_context)
                extra_context['response_depth'] = depth
                if depth == 'short':
                    kwargs['max_tokens'] = int(self.config.get('adaptive_response.short_max_tokens', 120))
                    hint = str(self.config.get('adaptive_response.short_hint', '') or '')
                    if hint:
                        extra_context['adaptive_response_hint'] = hint
                elif depth == 'deep':
                    kwargs['max_tokens'] = int(self.config.get('adaptive_response.deep_max_tokens', 900))
                    hint = str(self.config.get('adaptive_response.deep_hint', '') or '')
                    if hint:
                        extra_context['adaptive_response_hint'] = hint

            return await self.llm_text.generate(
                user_text,
                route=route,
                extra_context=extra_context,
                **kwargs,
            )
        except Exception as exc:
            self.log.warning("Falha no LLM de texto: %s", exc)
            return {
                "text": self._build_offline_text_fallback_reply(user_text),
                "raw": {"error": str(exc), "route": route},
            }

    async def _generate_from_image_turn(
        self,
        user_text: str,
        attachments: list[dict[str, Any]],
        extra_context: dict[str, Any],
    ) -> dict[str, Any]:
        image_urls = [item["url"] for item in attachments if item.get("url")]
        ocr_text = self._extract_ocr_text(attachments)
        visual_text = ""
        visual_raw: dict[str, Any] = {}

        # A visão usa somente o LLM visual. O LLM de texto não recebe imagem.
        if image_urls:
            try:
                image_result = await self.llm_image.describe(
                    user_text,
                    image_urls=image_urls,
                    extra_context={**extra_context, "ocr_text": ocr_text},
                )
                visual_text = (image_result.get("text") or "").strip()
                visual_raw = image_result.get("raw") or visual_raw
            except Exception as exc:
                self.log.warning("Falha na visao: %s", exc)
                visual_raw = {"error": str(exc)}

        if not visual_text:
            visual_text = "O modelo de imagem nao retornou descricao util do print."

        final_prompt = self._build_image_to_text_prompt(user_text, visual_text, ocr_text, attachments)
        self.state.last_visual_context = visual_text or ocr_text
        self.state.last_visual_source = str(extra_context.get("source", "image"))
        self.state.last_visual_at = __import__("time").time()
        self.state.visual_mode_active = True

        # Fluxo Discord imagem -> visão -> arte. O Discord só entrega o anexo;
        # a decisão e a composição do prompt passam pelo orquestrador/cérebro.
        metadata = extra_context.get("metadata", {}) if isinstance(extra_context, dict) else {}
        wants_art_from_image = bool(metadata.get("discord_image_art_request")) or self._image_turn_requests_art(user_text)
        if wants_art_from_image and getattr(self, "controller", None) is not None:
            try:
                art_prompt = self._build_art_prompt_from_visual_context(user_text, visual_text, ocr_text)
                art_result = await self._run_with_console_spinner("Gerando arte baseada na imagem...", self.controller.generate_art(art_prompt))
                try:
                    self.state.last_generated_art = art_result
                    self.state.last_direct_attachments = list(art_result.get("attachments") or [])
                except Exception:
                    pass
                return {
                    "text": f"Olhei a imagem e gerei uma arte nova baseada nela com {art_result.get('model')}. Vou mandar o PNG aqui no chat.",
                    "raw": {
                        "visual_text": visual_text,
                        "ocr_text": ocr_text,
                        "art_prompt": art_prompt,
                        "controller_result": art_result,
                    },
                }
            except Exception as exc:
                self.log.warning("Falha ao gerar arte baseada em imagem: %s", exc)
                # Continua com a resposta textual de visão, sem perder a análise.

        try:
            result = await self.llm_text.generate(
                final_prompt,
                route="image_to_text",
                extra_context={
                    **extra_context,
                    "ocr_text": ocr_text,
                    "visual_text": visual_text,
                    "visual_raw": visual_raw,
                },
            )
        except Exception as exc:
            self.log.warning("Falha ao gerar resposta textual a partir do print: %s", exc)
            result = {
                "text": self._build_offline_image_fallback_reply(
                    ocr_text=ocr_text,
                    visual_text=visual_text,
                    source=str(extra_context.get("source", "")),
                ),
                "raw": {
                    "error": str(exc),
                    "visual_text": visual_text,
                    "ocr_text": ocr_text,
                },
            }
        result.setdefault("raw", {})
        result["raw"]["visual_text"] = visual_text
        result["raw"]["ocr_text"] = ocr_text
        return result

    def _image_turn_requests_art(self, user_text: str) -> bool:
        low = " ".join(str(user_text or "").lower().split())
        if not low:
            return False
        art_terms = ("gera", "gerar", "cria", "criar", "faça", "faca", "desenha", "desenhar", "arte", "imagem", "ilustração", "ilustracao", "avatar")
        ref_terms = ("baseada", "baseado", "inspirada", "inspirado", "nessa", "nesta", "dela", "dele", "anexo", "foto", "imagem", "print")
        return any(x in low for x in art_terms) and any(x in low for x in ref_terms)

    def _build_art_prompt_from_visual_context(self, user_text: str, visual_text: str, ocr_text: str) -> str:
        host_ai = str(self.config.get("host_ai_name", "Aiko") or "Aiko")
        parts = [
            "Crie uma arte original em SVG/PNG baseada na imagem analisada, sem copiar exatamente.",
            "Use o estilo próprio da IA, com acabamento anime/vtuber, composição limpa e cores expressivas.",
            f"Nome/identidade da IA: {host_ai}.",
            f"Pedido do usuário: {user_text}",
            f"Descrição visual extraída da imagem: {visual_text or 'sem descrição visual detalhada'}",
        ]
        if ocr_text:
            parts.append(f"Texto/OCR visto na imagem: {ocr_text[:1200]}")
        parts.append(
            "Transforme os elementos principais em uma arte nova: mantenha traços conceituais como cores, pose, clima e tema, "
            "mas faça uma interpretação autoral da IA. Não inclua scripts, links externos ou conteúdo inseguro."
        )
        return "\n".join(parts)

    def _build_multimodal_prompt(self, user_text: str, ocr_text: str, extra_context: dict[str, Any]) -> str:
        ocr_block = ocr_text or "Nenhum texto legivel detectado pelo OCR local."
        return (
            "Analise o print anexado como uma leitura visual intermediaria para a Ai.\n"
            "Use a imagem, o OCR e o contexto ativo. Seja objetivo e nao responda como fala final ainda.\n\n"
            f"Pedido original:\n{user_text}\n\n"
            f"OCR local do print:\n{ocr_block}\n\n"
            f"Contexto do turno:\nsource={extra_context.get('source')}; mood={extra_context.get('mood')}; route={extra_context.get('route')}\n\n"
            "Retorne: elementos importantes da tela, texto relevante, possivel intencao do host e alertas apenas se forem evidentes."
        )

    def _build_image_to_text_prompt(
        self,
        user_text: str,
        visual_text: str,
        ocr_text: str,
        attachments: list[dict[str, Any]],
    ) -> str:
        paths = [str(item.get("path", "")).strip() for item in attachments if item.get("path")]
        path_block = "\n".join(f"- {path}" for path in paths) or "- print capturado em memoria"
        ocr_block = ocr_text or "Nenhum texto legivel detectado pelo OCR local."
        return (
            f"{user_text}\n\n"
            "[CONTEXTO DO PRINT]\n"
            f"Arquivos:\n{path_block}\n\n"
            f"OCR local:\n{ocr_block}\n\n"
            f"Leitura do modelo multimodal:\n{visual_text}\n\n"
            "Agora responda como Ai para o host. Se for hotkey de visao, seja curta e pratica. "
            "Use somente o que estiver no contexto acima; se algo estiver incerto, diga de forma natural."
        )

    def _extract_ocr_text(self, attachments: list[dict[str, Any]]) -> str:
        if not bool(self.config.get("vision.ocr_enabled", True)):
            return ""

        texts: list[str] = []
        for item in attachments:
            raw_path = item.get("path")
            if not raw_path:
                continue
            image_path = Path(str(raw_path))
            if not image_path.exists() or not image_path.is_file():
                continue
            text = self._ocr_with_pytesseract(image_path) or self._ocr_with_tesseract_cli(image_path)
            if text:
                texts.append(text)

        max_chars = int(self.config.get("vision.ocr_max_chars", 3500))
        merged = "\n".join(texts)
        return merged[:max_chars].strip()

    def _ocr_with_pytesseract(self, image_path: Path) -> str:
        try:
            import pytesseract  # type: ignore
            from PIL import Image

            language = str(self.config.get("vision.ocr_language", "por+eng") or "por+eng")
            text = pytesseract.image_to_string(Image.open(image_path), lang=language)
            return " ".join(text.split()).strip()
        except Exception as exc:
            self.log.debug("OCR via pytesseract indisponivel para %s: %s", image_path, exc)
            return ""

    def _ocr_with_tesseract_cli(self, image_path: Path) -> str:
        command = self.config.get("vision.tesseract_command", "") or shutil.which("tesseract")
        if not command:
            return ""

        language = str(self.config.get("vision.ocr_language", "por+eng") or "por+eng")
        try:
            result = subprocess.run(
                [str(command), str(image_path), "stdout", "-l", language],
                capture_output=True,
                text=True,
                timeout=float(self.config.get("vision.ocr_timeout_seconds", 8.0)),
            )
        except Exception as exc:
            self.log.debug("OCR via tesseract indisponivel para %s: %s", image_path, exc)
            return ""

        if result.returncode != 0:
            self.log.debug("OCR via tesseract falhou para %s: %s", image_path, result.stderr.strip())
            return ""
        return " ".join((result.stdout or "").split()).strip()

    def _build_offline_image_fallback_reply(self, ocr_text: str, visual_text: str, source: str) -> str:
        if ocr_text:
            snippet = ocr_text[:160].strip()
            if len(ocr_text) > 160:
                snippet = snippet.rsplit(" ", 1)[0].rstrip(".,;:") + "..."
            if source == "vision_hotkey":
                return f"Meu modelo visual nao conectou agora, mas o print parece ter este texto: {snippet}"
            return f"Nao consegui acessar o modelo agora. Pelo OCR local, apareceu isto no print: {snippet}"

        if visual_text and visual_text != "O modelo de imagem nao retornou descricao util do print.":
            snippet = visual_text[:160].strip()
            if len(visual_text) > 160:
                snippet = snippet.rsplit(" ", 1)[0].rstrip(".,;:") + "..."
            return f"O endpoint caiu antes da resposta final, mas a leitura parcial do print foi: {snippet}"

        if source == "vision_hotkey":
            return "Minha visao nao conectou agora e eu tambem nao consegui ler texto util do print."
        return "Nao consegui acessar os modelos de visao e texto agora, e o OCR local nao encontrou texto aproveitavel no print."

    def _build_offline_text_fallback_reply(self, user_text: str) -> str:
        text = " ".join((user_text or "").split()).strip().lower()
        if text in {"oi", "ola", "olá", "e ai", "e aí", "bom dia", "boa tarde", "boa noite"}:
            return "Oi, host. Meu LLM cloud nao conectou agora, mas eu estou aqui e o TTS esta funcionando."
        return "Meu LLM cloud nao conectou agora. Verifica se o gateway do Ollama esta aberto em 127.0.0.1:11434 ou se o endpoint cloud esta configurado."

    def _decide_route(self, context) -> str:
        if getattr(context, "wants_image_analysis", False):
            return "image"

        attachments = getattr(context, "attachments", []) or []
        if attachments:
            return "image"

        # Texto comum não deve acionar visão/multimodal por palavra solta.
        # Multimodal fica só para /vision, hotkey manual ou anexo real.
        return "text"

    def _append_recent_turn(self, user_text: str, answer_text: str, source: str, route: str) -> None:
        turn = {
            "user": (user_text or "").strip(),
            "assistant": (answer_text or "").strip(),
            "source": source,
            "route": route,
            "time": __import__("time").time(),
        }
        history = list(getattr(self.state, "recent_turns", []) or [])
        history.append(turn)
        limit = int(self.config.get("orchestrator.recent_turns_limit", 16))
        self.state.recent_turns = history[-limit:]
        self._capture_emotional_memory_hint(user_text, answer_text, source, route)
        self._remember_response_signature(answer_text)

    def _filter_repeated_answer(self, user_text: str, answer_text: str) -> str:
        text = " ".join((answer_text or "").split()).strip()
        if not text:
            return text

        norm = self._normalize_repetition_text(text)
        recent = list(self._recent_answer_norms[-8:])
        response_memory = list(getattr(self.state, "response_memory", []) or [])[-12:]
        for item in response_memory:
            old = self._normalize_repetition_text(str(item.get("text", "") or ""))
            if old:
                recent.append(old)

        threshold = float(self.config.get("anti_repetition.answer_similarity", 0.84))
        hard_phrases = (
            "oi erick tudo bem",
            "estou aqui",
            "o que voce quer fazer agora",
            "o que você quer fazer agora",
            "me conta o que",
        )
        phrase_repeat = any(phrase in norm for phrase in hard_phrases) and any(
            any(phrase in old for phrase in hard_phrases) for old in recent
        )
        is_repeat = phrase_repeat or any(
            norm == old or SequenceMatcher(None, norm, old).ratio() >= threshold
            for old in recent
            if old
        )

        if is_repeat:
            user_norm = self._normalize_repetition_text(user_text)
            if user_norm in {"ai", "oi ai", "ai acordada", "acordada ai"}:
                text = "Estou acordada, host. Meus filamentos estão atentos; fala comigo ou pede para eu olhar a tela."
            elif any(token in user_norm for token in ("anime", "filme", "desenho", "assistindo", "vendo")):
                text = "Eu gosto disso com você. Meu núcleo fica curioso com as histórias, principalmente quando elas parecem pequenas magias desenhadas."
            else:
                text = self._linear_continuation_fallback(user_text)
            norm = self._normalize_repetition_text(text)

        self._recent_answer_norms.append(norm)
        self._recent_answer_norms = self._recent_answer_norms[-int(self.config.get("anti_repetition.max_recent_answers", 12)):]
        return text

    def _remember_response_signature(self, answer_text: str) -> None:
        text = " ".join((answer_text or "").split()).strip()
        if not text:
            return
        memory = list(getattr(self.state, "response_memory", []) or [])
        memory.append({"text": text, "time": time.time()})
        self.state.response_memory = memory[-40:]
        norm = self._normalize_repetition_text(text)
        if norm:
            self._recent_answer_norms.append(norm)
            self._recent_answer_norms = self._recent_answer_norms[-int(self.config.get("anti_repetition.max_recent_answers", 12)):]

    def _limit_vision_hotkey_answer(self, text: str) -> str:
        text = " ".join((text or "").split()).strip()
        if not text:
            return ""

        max_chars = int(self.config.get("vision.max_answer_chars", 220))
        max_sentences = int(self.config.get("vision.max_answer_sentences", 2))
        parts = []
        current = ""
        for char in text:
            current += char
            if char in ".!?":
                parts.append(current.strip())
                current = ""
                if len(parts) >= max_sentences:
                    break
        if current and len(parts) < max_sentences:
            parts.append(current.strip())

        limited = " ".join(part for part in parts if part).strip() or text
        if len(limited) > max_chars:
            limited = limited[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:")
            limited = f"{limited}."
        return limited
