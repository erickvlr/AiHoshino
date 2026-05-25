from __future__ import annotations

import asyncio
import io
import json
import logging
import queue
import time
import urllib.parse
import wave
from collections import deque

import httpx
import numpy as np

try:
    import websockets
except Exception:  # pragma: no cover
    websockets = None

from services.stt_context import STTContextNormalizer
import sounddevice as sd

from app.state import TurnContext
from constants import EVENT_STT_FINAL, EVENT_STT_LISTENING_STARTED, EVENT_STT_LISTENING_STOPPED

try:
    import keyboard  # type: ignore
except Exception:  # pragma: no cover
    keyboard = None


class STTService:
    def __init__(self, config, state, event_bus, audio_devices=None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.audio_devices = audio_devices
        self.provider = config.get('stt.provider', 'deepgram')
        self.log = logging.getLogger('stt')
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._listener_task: asyncio.Task | None = None
        self._stream = None
        self._orchestrator = None
        self._tts = None
        self._last_input_rms = 0.0
        self._tts_interrupt_candidate_started_at = 0.0
        self._last_tts_interrupt_at = 0.0
        self.normalizer = STTContextNormalizer(config, state)

    def attach_orchestrator(self, orchestrator) -> None:
        self._orchestrator = orchestrator

    def attach_tts(self, tts) -> None:
        self._tts = tts

    def _interrupt_tts_for_user_speech(self) -> None:
        if not bool(getattr(self.state, 'ai_speaking', False)):
            return
        if not bool(self.config.get('stt.barge_in.enabled', True)):
            return

        now = time.time()
        # Proteção anti-eco: quando o TTS começa, Deepgram pode detectar a própria voz da Ai
        # como SpeechStarted/interim. Sem esse filtro, o TTS para no meio quase sempre.
        started_at = float(getattr(self.state, 'ai_speaking_started_at', 0.0) or 0.0)
        ignore_initial_ms = int(self.config.get('stt.barge_in.ignore_tts_initial_ms', 1200))
        if started_at and (now - started_at) * 1000.0 < ignore_initial_ms:
            return

        min_interval_ms = int(self.config.get('stt.barge_in.min_interrupt_interval_ms', 1800))
        if (now - self._last_tts_interrupt_at) * 1000.0 < min_interval_ms:
            return

        threshold = float(self.config.get('stt.barge_in.rms_threshold', self.config.get('audio.input.volume_interrupt_threshold', 0.085)))
        if float(getattr(self, '_last_input_rms', 0.0)) < threshold:
            self._tts_interrupt_candidate_started_at = 0.0
            return

        hold_ms = int(self.config.get('stt.barge_in.require_speech_ms', 360))
        if self._tts_interrupt_candidate_started_at <= 0.0:
            self._tts_interrupt_candidate_started_at = now
            return
        if (now - self._tts_interrupt_candidate_started_at) * 1000.0 < hold_ms:
            return

        self._last_tts_interrupt_at = now
        self._tts_interrupt_candidate_started_at = 0.0
        self.state.interrupt_requested = True
        self.state.ai_speaking = False
        tts = getattr(self, '_tts', None)
        if tts is not None:
            for method_name in ('interrupt', 'stop_current', 'cancel_current', 'stop'):
                method = getattr(tts, method_name, None)
                if callable(method):
                    try:
                        method()
                    except Exception as exc:
                        self.log.debug('Falha ao interromper TTS via %s: %s', method_name, exc)
                    break

    async def start_microphone(self) -> None:
        if not self.config.get('stt.enabled', True):
            return
        if self._listener_task and not self._listener_task.done():
            return
        self.state.stt_paused = False
        self._listener_task = asyncio.create_task(self._microphone_loop())
        # Inicia o monitor de hotkeys de modo (Shift Esq / Shift Dir) se ainda não estiver rodando
        if not hasattr(self, '_hotkey_task') or self._hotkey_task is None or self._hotkey_task.done():
            self._hotkey_task = asyncio.create_task(self._input_mode_hotkey_loop(), name='input_mode_hotkey')

    async def stop_microphone(self) -> None:
        self.state.stt_paused = True
        self.state.stt_listening = False
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._listener_task:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass
            self._listener_task = None
        hotkey_task = getattr(self, '_hotkey_task', None)
        if hotkey_task and not hotkey_task.done():
            hotkey_task.cancel()
            try:
                await hotkey_task
            except asyncio.CancelledError:
                pass
        self._hotkey_task = None
        await self.event_bus.publish(EVENT_STT_LISTENING_STOPPED, {'reason': 'manual'})

    async def pause(self) -> None:
        await self.stop_microphone()

    async def resume(self) -> None:
        await self.start_microphone()


    async def _input_mode_hotkey_loop(self) -> None:
        """Monitora Shift Esquerdo e Shift Direito para alternar modo de entrada de voz.

        Shift Esquerdo  -> modo discord: microfone local PAUSADO, IA ouve/responde via Discord.
        Shift Direito   -> modo pc:      microfone local ATIVO,  Discord voz ignorado.
        """
        if keyboard is None:
            self.log.warning("Hotkeys de modo de entrada indisponiveis: instale o pacote keyboard.")
            return

        left_shift_key  = self.config.get("audio.input.discord_mode_key",  "left shift")
        right_shift_key = self.config.get("audio.input.pc_mode_key",       "right shift")
        _last_mode = [getattr(self.state, "input_mode", "pc")]

        self.log.info("Hotkeys de modo: [%s] Discord | [%s] PC", left_shift_key, right_shift_key)
        print(f"[STT] Hotkeys: [{left_shift_key.upper()}] = Modo Discord  |  [{right_shift_key.upper()}] = Modo PC")

        try:
            while self.state.running:
                try:
                    left_pressed  = keyboard.is_pressed(left_shift_key)
                    right_pressed = keyboard.is_pressed(right_shift_key)
                except Exception:
                    await asyncio.sleep(0.2)
                    continue

                new_mode = None
                if left_pressed and _last_mode[0] != "discord":
                    new_mode = "discord"
                elif right_pressed and _last_mode[0] != "pc":
                    new_mode = "pc"

                if new_mode is not None:
                    _last_mode[0] = new_mode
                    self.state.input_mode = new_mode
                    if new_mode == "discord":
                        self.state.stt_paused = True
                        print("[STT] Modo DISCORD ativado -- microfone local pausado.")
                        self.log.info("input_mode -> discord (Shift Esquerdo)")
                    else:
                        self.state.stt_paused = False
                        print("[STT] Modo PC ativado -- microfone local retomado.")
                        self.log.info("input_mode -> pc (Shift Direito)")
                    await asyncio.sleep(0.4)
                else:
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warning("Loop de hotkeys de modo encerrado: %s", exc)

    async def transcribe_bytes(self, audio_bytes: bytes, filename: str = 'input.wav') -> str:
        if self.provider == 'deepgram':
            # Fallback não-streaming interno do próprio Deepgram, sem serviços externos alternativos.
            return await self._transcribe_deepgram_prerecorded(audio_bytes, filename)
        raise NotImplementedError(f'Provider de STT não suportado: {self.provider}. Configure stt.provider=deepgram.')


    async def _transcribe_deepgram_prerecorded(self, audio_bytes: bytes, filename: str) -> str:
        api_key = self.config.env(self.config.get('stt.deepgram.api_key_env', 'DEEPGRAM_API_KEY'), '')
        if not api_key:
            raise RuntimeError('DEEPGRAM_API_KEY não configurada para STT Deepgram.')
        model = self.config.get('stt.deepgram.model', 'nova-3')
        language = self.config.get('stt.deepgram.language', 'pt-BR')
        url = 'https://api.deepgram.com/v1/listen'
        params = {
            'model': model,
            'language': language,
            'smart_format': 'true',
            'punctuate': 'true',
        }
        headers = {
            'Authorization': f'Token {api_key}',
            'Content-Type': 'audio/wav',
        }
        async with httpx.AsyncClient(timeout=float(self.config.get('stt.request_timeout_seconds', 45))) as client:
            response = await client.post(url, params=params, headers=headers, content=audio_bytes)
            response.raise_for_status()
            payload = response.json()
        try:
            text = payload['results']['channels'][0]['alternatives'][0].get('transcript', '')
        except Exception:
            text = ''
        text, meta = self.normalizer.normalize(text, {'provider': 'deepgram', 'mode': 'prerecorded'})
        if text and self.config.get('stt.print_transcripts', True):
            raw = meta.get('stt_raw', text)
            print(f"Microfone/STT Deepgram > {text}" + (f"  [raw: {raw}]" if raw != text else ""))
        await self.event_bus.publish(EVENT_STT_FINAL, {'text': text, 'metadata': meta})
        return text

    def _echo_guard_active(self) -> bool:
        if not bool(self.config.get('stt.echo_guard.enabled', True)):
            return False
        if not bool(getattr(self.state, 'ai_speaking', False)):
            return False
        started_at = float(getattr(self.state, 'ai_speaking_started_at', 0.0) or 0.0)
        extra_ms = int(self.config.get('stt.echo_guard.release_delay_ms', 900))
        now = time.time()
        if started_at <= 0.0:
            return True
        return (now - started_at) * 1000.0 >= 0.0 or (now - started_at) * 1000.0 < extra_ms

    def _should_mute_stt_audio(self) -> bool:
        return bool(self.config.get('stt.echo_guard.mute_while_tts', True)) and bool(getattr(self.state, 'ai_speaking', False))

    def _looks_like_recent_tts_echo(self, text: str) -> bool:
        if not text or not bool(self.config.get('stt.echo_guard.drop_ai_echo_transcripts', True)):
            return False
        if bool(getattr(self.state, 'ai_speaking', False)):
            return True
        ended_at = float(getattr(self.state, 'ai_speaking_ended_at', 0.0) or 0.0)
        if ended_at and (time.time() - ended_at) * 1000.0 < int(self.config.get('stt.echo_guard.release_delay_ms', 900)):
            return True
        return False

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.log.debug('status do stream: %s', status)
        chunk = indata.copy().reshape(-1)
        try:
            self._last_input_rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))
        except Exception:
            self._last_input_rms = 0.0
        self._audio_queue.put(chunk)

    def _push_to_talk_active(self) -> bool:
        if not self.config.get('audio.input.push_to_talk_enabled', False):
            return True
        if keyboard is None:
            return False
        return bool(keyboard.is_pressed(self.config.get('audio.input.push_to_talk_key', 'right ctrl')))

    async def _microphone_loop(self) -> None:
        sample_rate = int(self.config.get('audio.input.sample_rate', 16000))
        channels = int(self.config.get('audio.input.channels', 1))
        dtype = self.config.get('audio.input.dtype', 'float32')
        chunk_ms = int(self.config.get('audio.input.chunk_ms', 40))
        blocksize = max(1, int(sample_rate * (chunk_ms / 1000.0)))
        silence_ms = int(self.config.get('audio.input.silence_ms', 700))
        max_utterance_seconds = float(self.config.get('audio.input.max_utterance_seconds', self.config.get('stt.phrase_time_limit_seconds', 18)))
        threshold = float(self.config.get('audio.input.volume_interrupt_threshold', 0.032))
        pre_speech_buffer_ms = int(self.config.get('audio.input.pre_speech_buffer_ms', 240))
        min_speech_ms = int(self.config.get('audio.input.min_speech_ms', 180))
        pre_roll_blocks = max(1, int(pre_speech_buffer_ms / chunk_ms))
        silence_blocks_limit = max(1, int(silence_ms / chunk_ms))
        min_speech_blocks = max(1, int(min_speech_ms / chunk_ms))
        device_index = self.audio_devices.resolve_input_device() if self.audio_devices else None

        if self.provider == 'deepgram' and bool(self.config.get('stt.deepgram.streaming', True)):
            await self._microphone_loop_deepgram(sample_rate, channels, dtype, blocksize, device_index)
            return

        # Console limpo: não imprime status contínuo de escuta do STT.
        pre_buffer: deque[np.ndarray] = deque(maxlen=pre_roll_blocks)
        utterance: list[np.ndarray] = []
        speaking = False
        silence_blocks = 0
        speech_blocks = 0
        speech_started_at = 0.0

        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=blocksize,
            device=device_index,
            callback=self._callback,
        )
        self._stream.start()
        self.state.stt_listening = True
        await self.event_bus.publish(EVENT_STT_LISTENING_STARTED, {'device_index': device_index})

        try:
            while self.state.running and not self.state.stt_paused:
                chunk = await asyncio.to_thread(self._audio_queue.get)
                if not self._push_to_talk_active() and not self.config.get('audio.input.open_listen_enabled', True):
                    continue
                rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
                is_voice = rms >= threshold
                pre_buffer.append(chunk)

                if is_voice and not speaking:
                    speaking = True
                    speech_started_at = time.monotonic()
                    utterance = list(pre_buffer)
                    silence_blocks = 0
                    speech_blocks = 1
                    continue

                if speaking:
                    utterance.append(chunk)
                    if is_voice:
                        speech_blocks += 1
                        silence_blocks = 0
                    else:
                        silence_blocks += 1

                    elapsed = time.monotonic() - speech_started_at
                    should_finalize = silence_blocks >= silence_blocks_limit or elapsed >= max_utterance_seconds
                    if should_finalize:
                        if speech_blocks >= min_speech_blocks:
                            audio_bytes = self._pack_wav(np.concatenate(utterance), sample_rate)
                            text = await self.transcribe_bytes(audio_bytes, filename='microphone.wav')
                            if text and self._orchestrator is not None:
                                text, meta = self.normalizer.normalize(text, {'rms_threshold': threshold, 'provider': self.provider, 'mode': 'chunked'})
                                if text and not self._looks_like_recent_tts_echo(text):
                                    context = TurnContext(user_text=text, source='microphone', wants_voice=True, metadata=meta)
                                    await self._orchestrator.submit_turn(context)
                        speaking = False
                        utterance = []
                        silence_blocks = 0
                        speech_blocks = 0
        finally:
            self.state.stt_listening = False
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            await self.event_bus.publish(EVENT_STT_LISTENING_STOPPED, {'reason': 'loop_ended'})


    def _deepgram_streaming_urls(self, sample_rate: int, channels: int) -> list[str]:
        """Monta URLs do Deepgram Live com retry seguro.

        HTTP 400 no WebSocket do Deepgram quase sempre vem de query string inválida
        ou combinação de parâmetros não aceita. A primeira URL usa a configuração do
        usuário; a segunda remove recursos opcionais e mantém só o necessário.
        """
        model = str(self.config.get('stt.deepgram.model', 'nova-3') or 'nova-3').strip()
        language = str(self.config.get('stt.deepgram.language', 'pt-BR') or 'pt-BR').strip()

        base_params = {
            'model': model,
            'language': language,
            'encoding': 'linear16',
            'sample_rate': str(int(sample_rate)),
            'channels': str(int(channels)),
        }

        interim_enabled = bool(self.config.get('stt.deepgram.interim_results', True))
        endpointing_ms = int(self.config.get('stt.deepgram.endpointing_ms', 320))
        utterance_end_ms = int(self.config.get('stt.deepgram.utterance_end_ms', 650))

        preferred = dict(base_params)
        preferred['interim_results'] = 'true' if interim_enabled else 'false'
        preferred['endpointing'] = str(max(10, endpointing_ms))

        # utterance_end_ms depende de interim_results. Mandar com interim=false pode gerar HTTP 400.
        if interim_enabled and utterance_end_ms > 0:
            preferred['utterance_end_ms'] = str(max(1000, utterance_end_ms))

        if bool(self.config.get('stt.deepgram.vad_events', True)):
            preferred['vad_events'] = 'true'
        if bool(self.config.get('stt.deepgram.smart_format', False)):
            preferred['smart_format'] = 'true'
        if bool(self.config.get('stt.deepgram.punctuate', False)):
            preferred['punctuate'] = 'true'

        # URL minimalista para contornar HTTP 400 causado por parâmetros opcionais.
        safe = dict(base_params)
        safe['interim_results'] = 'true'
        safe['endpointing'] = str(max(10, endpointing_ms))

        urls = []
        for params in (preferred, safe):
            url = 'wss://api.deepgram.com/v1/listen?' + urllib.parse.urlencode(params)
            if url not in urls:
                urls.append(url)
        return urls

    async def _deepgram_connect(self, url: str, headers: dict):
        connect_kwargs = {'ping_interval': 20, 'ping_timeout': 20, 'close_timeout': 5}
        try:
            return await websockets.connect(url, additional_headers=headers, **connect_kwargs)
        except TypeError as exc:
            if 'additional_headers' not in str(exc):
                raise
            return await websockets.connect(url, extra_headers=headers, **connect_kwargs)

    def _close_current_audio_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _drain_audio_queue(self) -> None:
        try:
            while True:
                self._audio_queue.get_nowait()
        except queue.Empty:
            return

    async def _microphone_loop_deepgram(self, sample_rate: int, channels: int, dtype: str, blocksize: int, device_index) -> None:
        if websockets is None:
            raise RuntimeError('Pacote websockets não instalado. Instale websockets ou desative stt.deepgram.streaming.')
        api_key = self.config.env(self.config.get('stt.deepgram.api_key_env', 'DEEPGRAM_API_KEY'), '')
        if not api_key:
            raise RuntimeError('DEEPGRAM_API_KEY não configurada. STT está em Deepgram-only; fallback externo foi removido.')

        self.log.info('STT Deepgram streaming ouvindo no dispositivo de entrada: %s', device_index)
        self._drain_audio_queue()
        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=blocksize,
            device=device_index,
            callback=self._callback,
        )
        self._stream.start()
        self.state.stt_listening = True
        await self.event_bus.publish(EVENT_STT_LISTENING_STARTED, {'device_index': device_index, 'provider': 'deepgram_streaming'})

        stream_urls = self._deepgram_streaming_urls(sample_rate, channels)
        final_segments: list[str] = []
        last_partial = ''
        last_submitted_text = ''
        last_submit_at = 0.0

        async def sender(ws) -> None:
            try:
                while self.state.running and not self.state.stt_paused:
                    chunk = await asyncio.to_thread(self._audio_queue.get)
                    if self._should_mute_stt_audio():
                        self._drain_audio_queue()
                        await asyncio.sleep(0.03)
                        continue
                    if not self._push_to_talk_active() and not self.config.get('audio.input.open_listen_enabled', True):
                        continue
                    pcm = self._float32_to_pcm16_bytes(chunk)
                    await ws.send(pcm)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.log.debug('Deepgram sender finalizado: %s', exc)

        async def receiver(ws) -> None:
            nonlocal final_segments, last_partial, last_submitted_text, last_submit_at
            async for message in ws:
                try:
                    payload = json.loads(message)
                except Exception:
                    continue
                # Deepgram às vezes manda lista ou tipo inesperado — ignorar
                if not isinstance(payload, dict):
                    continue
                msg_type = payload.get('type')
                # SpeechStarted: Deepgram detectou início de voz — sinaliza para o patience parar
                if msg_type == 'SpeechStarted':
                    self.state.stt_user_speaking = True
                    self.state.last_user_activity_at = time.time()
                    self._interrupt_tts_for_user_speech()
                    continue
                if msg_type == 'UtteranceEnd':
                    self.state.stt_user_speaking = False
                    raw_candidate = ' '.join(seg for seg in final_segments if seg).strip() or (last_partial or '').strip()
                    now_submit = time.time()
                    if raw_candidate and not (raw_candidate == last_submitted_text and (now_submit - last_submit_at) < 1.2):
                        await self._submit_deepgram_final(final_segments, last_partial)
                        last_submitted_text = raw_candidate
                        last_submit_at = now_submit
                    final_segments = []
                    last_partial = ''
                    continue
                # Ignorar mensagens de metadados, erros e keepalive
                if msg_type in ('Metadata', 'Error', 'Warning', None):
                    continue
                channel = payload.get('channel') or {}
                alternatives = channel.get('alternatives') or []
                if not alternatives:
                    continue
                transcript = (alternatives[0].get('transcript') or '').strip()
                if not transcript:
                    continue
                if self._looks_like_recent_tts_echo(transcript):
                    self.log.debug('STT echo_guard: ignorando transcript durante TTS: %s', transcript)
                    final_segments = []
                    last_partial = ''
                    continue
                # Parcial: usuário está falando — atualiza atividade
                if not payload.get('is_final'):
                    self.state.stt_user_speaking = True
                    self.state.last_user_activity_at = time.time()
                    self._interrupt_tts_for_user_speech()
                    last_partial = transcript
                else:
                    final_segments.append(transcript)
                if payload.get('speech_final'):
                    self.state.stt_user_speaking = False
                    raw_candidate = ' '.join(seg for seg in final_segments if seg).strip() or (last_partial or '').strip()
                    now_submit = time.time()
                    if raw_candidate and not (raw_candidate == last_submitted_text and (now_submit - last_submit_at) < 1.2):
                        await self._submit_deepgram_final(final_segments, last_partial)
                        last_submitted_text = raw_candidate
                        last_submit_at = now_submit
                    final_segments = []
                    last_partial = ''

        async def run_session(ws) -> None:
            sender_task = asyncio.create_task(sender(ws), name='deepgram_sender')
            receiver_task = asyncio.create_task(receiver(ws), name='deepgram_receiver')
            done, pending = await asyncio.wait({sender_task, receiver_task}, return_when=asyncio.FIRST_EXCEPTION)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc:
                    raise exc

        try:
            headers = {'Authorization': f'Token {api_key}'}
            last_exc: Exception | None = None
            for attempt, stream_url in enumerate(stream_urls, start=1):
                try:
                    if attempt > 1:
                        self.log.warning('Deepgram streaming: tentando URL segura/minimalista após falha anterior.')
                    async with await self._deepgram_connect(stream_url, headers) as ws:
                        await run_session(ws)
                    last_exc = None
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    self.log.warning('Deepgram streaming tentativa %s/%s falhou: %s', attempt, len(stream_urls), exc)
                    # Se a falha foi na primeira URL por HTTP 400, tenta a versão segura.
                    if attempt < len(stream_urls):
                        await asyncio.sleep(0.35)
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warning('Deepgram streaming falhou: %s', exc)
            if bool(self.config.get('stt.deepgram.fallback_to_prerecorded_on_stream_error', True)):
                self.log.warning('Ativando fallback Deepgram prerecorded/chunked na mesma API.')
                # Fecha o stream antigo antes do fallback; antes ficava aberto e podia derrubar o app.
                self.state.stt_listening = False
                self._close_current_audio_stream()
                await self.event_bus.publish(EVENT_STT_LISTENING_STOPPED, {'reason': 'deepgram_stream_error_fallback'})
                await self._microphone_loop_chunked_deepgram(sample_rate, channels, dtype, blocksize, device_index)
                return
            raise
        finally:
            self.state.stt_listening = False
            self._close_current_audio_stream()
            await self.event_bus.publish(EVENT_STT_LISTENING_STOPPED, {'reason': 'deepgram_loop_ended'})


    async def _microphone_loop_chunked_deepgram(self, sample_rate: int, channels: int, dtype: str, blocksize: int, device_index) -> None:
        """Fallback robusto: usa o mesmo Deepgram, mas por chunks WAV quando o streaming cai."""
        old_streaming = self.config.get('stt.deepgram.streaming', True)
        try:
            if hasattr(self.config, 'set'):
                self.config.set('stt.deepgram.streaming', False)
            await self._microphone_loop()
        finally:
            if hasattr(self.config, 'set'):
                self.config.set('stt.deepgram.streaming', old_streaming)

    async def _submit_deepgram_final(self, final_segments: list[str], last_partial: str = '') -> None:
        raw = ' '.join(seg for seg in final_segments if seg).strip() or (last_partial or '').strip()
        text, meta = self.normalizer.normalize(raw, {'provider': 'deepgram', 'mode': 'streaming'})
        if not text:
            return
        if self._looks_like_recent_tts_echo(text):
            self.log.debug('STT echo_guard: descartando final provável eco do TTS: %s', text)
            return
        if self.config.get('stt.print_transcripts', True):
            raw_text = meta.get('stt_raw', text)
            print(f"Microfone/STT Deepgram > {text}" + (f"  [raw: {raw_text}]" if raw_text != text else ""))
        await self.event_bus.publish(EVENT_STT_FINAL, {'text': text, 'metadata': meta})
        if self._orchestrator is not None:
            context = TurnContext(user_text=text, source='microphone_deepgram', wants_voice=True, metadata=meta)
            await self._orchestrator.submit_turn(context)

    def _float32_to_pcm16_bytes(self, audio: np.ndarray) -> bytes:
        clipped = np.clip(audio, -1.0, 1.0)
        return (clipped * 32767).astype(np.int16).tobytes()

    def _pack_wav(self, audio: np.ndarray, sample_rate: int) -> bytes:
        clipped = np.clip(audio, -1.0, 1.0)
        int16_audio = (clipped * 32767).astype(np.int16)
        with io.BytesIO() as buffer:
            with wave.open(buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(int16_audio.tobytes())
            return buffer.getvalue()
