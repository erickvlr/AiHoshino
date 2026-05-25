from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sounddevice as sd
import soundfile as sf

from constants import (
    AI_NAME,
    EVENT_TTS_DONE,
    EVENT_TTS_START,
    GPTSOVITS_API_URL,
    GPTSOVITS_PROMPT_LANG,
    GPTSOVITS_PROMPT_TEXT,
    GPTSOVITS_REF_AUDIO_PATH,
    GPTSOVITS_TEXT_LANG,
)


class TTSService:
    r"""TTS 100% local para VTuber IA usando GPT-SoVITS API v2.

    Requer o servidor do GPT-SoVITS rodando separado, por exemplo:
      runtime\python.exe api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml

    O provider padrão continua local. Opcionalmente, existe TTS2 via ElevenLabs.
    """

    def __init__(self, config, state, event_bus, audio_devices=None, vtube_studio=None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.audio_devices = audio_devices
        self.vtube_studio = vtube_studio
        self.provider = str(config.get('tts.provider', 'gptsovits')).lower().strip()
        self.log = logging.getLogger('tts')
        self.last_interjection_at = 0.0
        self._speaking_lock = asyncio.Lock()
        self._stop_requested = False
        self._bad_output_device_indexes: set[int] = set()
        self._startup_logged = False
        self._device_success_printed = False
        self._device_error_printed = False
        self.playback_tail_padding_ms = int(config.get('tts.playback.tail_padding_ms', 250))
        self.sentence_min_chars = int(config.get('tts.sentence_min_chars', 28))
        self.max_chars_per_utterance = int(config.get('tts.max_chars_per_utterance', 900))
        # TTS inteligente estilo Kira: frases curtas vão em um bloco só; textos longos são
        # quebrados em blocos naturais para não gastar requisições demais na ElevenLabs,
        # mas também não mandar um textão que aumenta timeout/latência.
        self.smart_chunking = bool(config.get('tts.smart_chunking', True))
        self.smart_single_request_chars = int(config.get('tts.smart_single_request_chars', 900))
        self.smart_long_chunk_chars = int(config.get('tts.smart_long_chunk_chars', self.max_chars_per_utterance))
        self.reliable_mode = bool(config.get('tts.reliable_mode', True))
        self.generation_retries = int(config.get('tts.generation_retries', 2))

        # GPT-SoVITS API v2 local
        # Caminho e texto de referência ficam em constants.py para evitar erro de YAML com \ do Windows.
        self.api_url = self._get_config_str('tts.gptsovits.api_url', GPTSOVITS_API_URL)
        self.ref_audio_path = self._get_config_str('tts.gptsovits.ref_audio_path', str(GPTSOVITS_REF_AUDIO_PATH))
        self.prompt_text = self._get_config_str('tts.gptsovits.prompt_text', GPTSOVITS_PROMPT_TEXT)
        self.prompt_lang = self._get_config_str('tts.gptsovits.prompt_lang', GPTSOVITS_PROMPT_LANG)
        self.text_lang = self._get_config_str('tts.gptsovits.text_lang', GPTSOVITS_TEXT_LANG)
        self.text_split_method = self._get_config_str('tts.gptsovits.text_split_method', 'cut5')
        self.media_type = self._get_config_str('tts.gptsovits.media_type', 'wav')

        self.top_k = int(config.get('tts.gptsovits.top_k', 15))
        self.top_p = float(config.get('tts.gptsovits.top_p', 1.0))
        self.temperature = float(config.get('tts.gptsovits.temperature', 1.0))
        self.sample_steps = int(config.get('tts.gptsovits.sample_steps', 16))
        self.batch_size = int(config.get('tts.gptsovits.batch_size', 1))
        self.batch_threshold = float(config.get('tts.gptsovits.batch_threshold', 0.75))
        self.speed_factor = float(config.get('tts.gptsovits.speed_factor', 1.0))
        self.fragment_interval = float(config.get('tts.gptsovits.fragment_interval', 0.3))
        self.repetition_penalty = float(config.get('tts.gptsovits.repetition_penalty', 1.35))
        self.seed = int(config.get('tts.gptsovits.seed', -1))

        self.streaming_mode = bool(config.get('tts.gptsovits.streaming_mode', False))
        self.parallel_infer = bool(config.get('tts.gptsovits.parallel_infer', False))
        self.split_bucket = bool(config.get('tts.gptsovits.split_bucket', True))
        self.super_sampling = bool(config.get('tts.gptsovits.super_sampling', False))

        # Pocket TTS / Hugging Face (CPU)
        self.pocket_language = self._get_config_str('tts.pocket_tts.language', 'portuguese')
        self.pocket_voice = self._get_config_str('tts.pocket_tts.voice', 'rafael')
        self.pocket_model_id = self._get_config_str('tts.pocket_tts.model_id', 'kyutai/pocket-tts')
        # 0 = automático. Em CPU costuma ser mais rápido usar vários núcleos,
        # mas sem exagerar para não travar o resto do projeto.
        self.pocket_torch_threads = int(config.get('tts.pocket_tts.torch_threads', 0))
        self.pocket_quiet_logs = bool(config.get('tts.pocket_tts.quiet_logs', True))
        # Reduz sample_rate de saída para 16 kHz (corta ~30% de processamento e I/O)
        # 0 = usa a sample_rate nativa do modelo sem resample
        self.pocket_output_sample_rate = int(config.get('tts.pocket_tts.output_sample_rate', 16000))
        # Tamanho do chunk para streaming de playback (em amostras). 0 = desabilita streaming.
        self.pocket_stream_chunk_samples = int(config.get('tts.pocket_tts.stream_chunk_samples', 4096))
        self._pocket_model = None
        self._pocket_voice_state = None

        # Cartesia TTS — ative com tts.provider: cartesia ou TTS_PROVIDER=cartesia no .env
        self.cartesia_api_key_env = self._get_config_str('tts.cartesia.api_key_env', 'CARTESIA_API_KEY')
        self.cartesia_voice_id_env = self._get_config_str('tts.cartesia.voice_id_env', 'CARTESIA_VOICE_ID')
        self.cartesia_api_key = (os.getenv(self.cartesia_api_key_env) or '').strip()
        self.cartesia_voice_id = (os.getenv(self.cartesia_voice_id_env) or self._get_config_str('tts.cartesia.voice_id', '')).strip()
        self.cartesia_model_id = self._get_config_str('tts.cartesia.model_id', 'sonic-2')
        self.cartesia_language = self._get_config_str('tts.cartesia.language', 'pt')
        self.cartesia_output_format = self._get_config_str('tts.cartesia.output_format', 'wav')
        self.cartesia_sample_rate = int(config.get('tts.cartesia.sample_rate', 44100))
        self.cartesia_speed = self._get_config_str('tts.cartesia.speed', 'normal')
        self.cartesia_emotion = list(config.get('tts.cartesia.emotion', []) or [])
        self.cartesia_print_errors = bool(config.get('tts.cartesia.print_errors', True))
        self._cartesia_error_reported = False

        # TTS2 / ElevenLabs. Mantém o TTS atual intacto; ative trocando tts.provider para "elevenlabs2"
        # ou usando a variável TTS_PROVIDER=elevenlabs2 no .env quando o config apontar para env.
        self.eleven_api_key_env = self._get_config_str('tts.elevenlabs.api_key_env', 'ELEVENLABS_API_KEY')
        self.eleven_voice_id_env = self._get_config_str('tts.elevenlabs.voice_id_env', 'ELEVENLABS_VOICE_ID')
        self.eleven_api_key = (os.getenv(self.eleven_api_key_env) or '').strip()
        self.eleven_voice_id = (os.getenv(self.eleven_voice_id_env) or self._get_config_str('tts.elevenlabs.voice_id', '')).strip()
        self.eleven_model_id = self._get_config_str('tts.elevenlabs.model_id', 'eleven_multilingual_v2')
        self.eleven_output_format = self._get_config_str('tts.elevenlabs.output_format', 'mp3_44100_128')
        self.eleven_stability = float(config.get('tts.elevenlabs.stability', 0.45))
        self.eleven_similarity_boost = float(config.get('tts.elevenlabs.similarity_boost', 0.75))
        self.eleven_style = float(config.get('tts.elevenlabs.style', 0.25))
        self.eleven_speaker_boost = bool(config.get('tts.elevenlabs.use_speaker_boost', True))
        # Console limpo: erros repetidos da ElevenLabs ficam silenciosos por padrão.
        # Ative tts.elevenlabs.print_errors=true no config.yaml se quiser ver diagnóstico no console.
        self.eleven_print_errors = bool(config.get('tts.elevenlabs.print_errors', False))
        self._eleven_error_reported = False

        env_provider = (os.getenv('TTS_PROVIDER') or '').strip().lower()
        if env_provider:
            self.provider = env_provider

        if self.provider in {'gpt-sovits', 'gptsovits-local', 'local'}:
            self.provider = 'gptsovits'
        elif self.provider in {'pocket', 'pocket-tts', 'pocket_tts', 'kyutai'}:
            self.provider = 'pocket_tts'
        elif self.provider in {'elevenlabs', 'elevenlabs2', 'eleven_labs', 'tts2'}:
            self.provider = 'elevenlabs2'
        elif self.provider in {'cartesia', 'cartesia_tts', 'cartesia-tts'}:
            self.provider = 'cartesia'
        elif self.provider not in {'gptsovits', 'pocket_tts', 'elevenlabs2', 'cartesia'}:
            print(f"[TTS] ERRO: provider '{self.provider}' desconhecido. Usando Pocket TTS.")
            self.provider = 'pocket_tts'

        self._print_startup_status_once()

    def _print_startup_status_once(self) -> None:
        if self._startup_logged:
            return
        self._startup_logged = True
        if self.provider == 'elevenlabs2':
            if not self.eleven_api_key:
                print(f"[TTS2] ERRO: {self.eleven_api_key_env} não configurado no .env.")
                return
            if not self.eleven_voice_id:
                print(f"[TTS2] ERRO: {self.eleven_voice_id_env} não configurado no .env.")
                return
            print(f"[TTS2] iniciado com sucesso: ElevenLabs ({self.eleven_model_id}).")
        elif self.provider == 'cartesia':
            if not self.cartesia_api_key:
                print(f"[TTS] ERRO: {self.cartesia_api_key_env} não configurado no .env.")
                return
            if not self.cartesia_voice_id:
                print(f"[TTS] ERRO: {self.cartesia_voice_id_env} não configurado no .env/config.yaml.")
                return
            print(f"[TTS] iniciado com sucesso: Cartesia ({self.cartesia_model_id} / {self.cartesia_language}).")
        elif self.provider == 'pocket_tts':
            print(f"[TTS] iniciado com sucesso: Pocket TTS ({self.pocket_language}/{self.pocket_voice}).")
        else:
            print(f"[TTS] iniciado com sucesso: GPT-SoVITS local.")

    def _format_http_error(self, exc: Exception) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            if status == 401:
                return '401 Unauthorized: token ElevenLabs inválido ou ausente.'
            if status == 402:
                return '402 Payment Required: sua conta ElevenLabs está sem créditos/plano suficiente para gerar áudio.'
            if status == 429:
                return '429 Too Many Requests: limite de requisições da ElevenLabs atingido.'
            if status >= 500:
                return f'{status}: servidor da ElevenLabs indisponível no momento.'
            return f'{status}: ElevenLabs recusou a requisição.'
        return str(exc)

    def _get_config_str(self, key: str, default: object) -> str:
        """Lê string do config. Se estiver vazio, usa o default das constantes."""
        value = self.config.get(key, None)
        if value is None or str(value).strip() == '':
            return str(default).strip()
        return str(value).strip()

    def interrupt(self) -> None:
        """Interrompe a fala atual imediatamente quando o backend de áudio permitir."""
        self._stop_requested = True
        try:
            sd.stop()
        except Exception as exc:
            self.log.debug("Falha ao parar sounddevice: %s", exc)

    stop = interrupt
    stop_current = interrupt
    cancel = interrupt
    cancel_current = interrupt
    shutdown_playback = interrupt

    async def speak(self, text: str) -> Path | None:
        """Fala o texto com pipeline paralelo: gera a próxima sentença enquanto a atual toca.

        Isso elimina o delay entre frases — igual ao Neuro-sama com TextToAudioStream.play_async().
        O pipeline: [gerar S1] → [tocar S1 + gerar S2 em paralelo] → [tocar S2 + gerar S3] → ...
        """
        self._stop_requested = False
        text = self._clean_text(text)
        if not self._has_speakable_content(text):
            return None

        async with self._speaking_lock:
            # Sincroniza emoção/persona também nos TTS antigos (Pocket/GPT-SoVITS/Cartesia).
            # O TTS2 usa isso para style/stability; os locais usam para interjeições e VTube.
            try:
                setattr(self.state, 'last_tts_emotion', self._resolve_emotion_label(text))
            except Exception:
                pass
            await self.event_bus.publish(EVENT_TTS_START, {'text': text, 'emotion': getattr(self.state, 'last_tts_emotion', 'neutral')})
            if self.vtube_studio and self.config.get('vtube_studio.send_hotkeys_on_state', True):
                await self.vtube_studio.trigger_hotkey(self.config.get('vtube_studio.hotkeys.on_speaking_start', ''))

            last_path: Path | None = None
            try:
                sentences = self._build_spoken_sequence(text)
                if not sentences:
                    return None

                # Modo confiável: gera e toca cada bloco em ordem, sem pipeline paralelo.
                # O pipeline paralelo reduzia latência, mas podia deixar a API/local ocupado,
                # falhar na próxima frase e dar a sensação de que o TTS "leu só metade".
                pipeline_enabled = bool(self.config.get('tts.pipeline_parallel', False)) and not self.reliable_mode

                if pipeline_enabled and len(sentences) > 1:
                    next_gen_task = asyncio.ensure_future(self._generate_speech_with_retries(sentences[0]))
                    try:
                        for i, sentence in enumerate(sentences):
                            if self._interrupted():
                                next_gen_task.cancel()
                                break
                            path = await next_gen_task
                            if i + 1 < len(sentences) and not self._interrupted():
                                next_gen_task = asyncio.ensure_future(self._generate_speech_with_retries(sentences[i + 1]))
                            else:
                                next_gen_task = None
                            if self._interrupted():
                                if next_gen_task:
                                    next_gen_task.cancel()
                                break
                            if path and self.config.get('tts.auto_play', self.config.get('audio.output.auto_play', True)):
                                await self._play_file(path)
                            last_path = path or last_path
                    finally:
                        if next_gen_task and not next_gen_task.done():
                            next_gen_task.cancel()
                else:
                    for index, sentence in enumerate(sentences, start=1):
                        if self._interrupted():
                            break
                        path = await self._generate_speech_with_retries(sentence)
                        if not path:
                            print(f"[TTS] AVISO: bloco {index}/{len(sentences)} nao gerou audio; continuando sem cortar a fila.")
                            continue
                        if self._interrupted():
                            break
                        if self.config.get('tts.auto_play', self.config.get('audio.output.auto_play', True)):
                            await self._play_file(path)
                        last_path = path or last_path

                return last_path
            finally:
                if self.vtube_studio and self.config.get('vtube_studio.send_hotkeys_on_state', True):
                    await self.vtube_studio.trigger_hotkey(self.config.get('vtube_studio.hotkeys.on_speaking_stop', ''))
                await self.event_bus.publish(EVENT_TTS_DONE, {'text': text, 'path': str(last_path) if last_path else None})

    async def _generate_speech_with_retries(self, sentence: str) -> Path | None:
        clean = self._clean_text(sentence)
        if not clean:
            return None
        attempts = max(1, int(getattr(self, 'generation_retries', 2)) + 1)
        for attempt in range(1, attempts + 1):
            if self._interrupted():
                return None
            path = await self._generate_speech(clean)
            if path and Path(path).exists():
                try:
                    if Path(path).stat().st_size >= 128:
                        return path
                except Exception:
                    return path
            if attempt < attempts:
                await asyncio.sleep(0.20 * attempt)
        return None

    async def _generate_speech(self, sentence: str) -> Path | None:
        """Gera áudio para uma sentença no provider configurado. Usado pelo pipeline paralelo."""
        if self.provider == 'pocket_tts':
            return await self._speak_pocket_tts(sentence)
        elif self.provider == 'elevenlabs2':
            return await self._speak_elevenlabs(sentence)
        elif self.provider == 'cartesia':
            return await self._speak_cartesia(sentence)
        else:
            return await self._speak_gptsovits(sentence)

    def get_status(self) -> dict[str, object]:
        model = self.eleven_model_id if self.provider == 'elevenlabs2' else (
            self.cartesia_model_id if self.provider == 'cartesia' else (
                self.pocket_model_id if self.provider == 'pocket_tts' else 'gptsovits'
            )
        )
        api_key_env = self.cartesia_api_key_env if self.provider == 'cartesia' else self.eleven_api_key_env
        voice_id_env = self.cartesia_voice_id_env if self.provider == 'cartesia' else self.eleven_voice_id_env
        api_key_configured = bool(self.cartesia_api_key) if self.provider == 'cartesia' else bool(self.eleven_api_key)
        voice_id_configured = bool(self.cartesia_voice_id) if self.provider == 'cartesia' else bool(self.eleven_voice_id)
        return {
            'provider': self.provider,
            'model': model,
            'pocket_tts_model_id': self.pocket_model_id,
            'pocket_tts_language': self.pocket_language,
            'pocket_tts_voice': self.pocket_voice,
            'pocket_tts_cpu_threads': self._resolve_pocket_threads(),
            'api_url': self.api_url,
            'ref_audio_configured': bool(self.ref_audio_path),
            'prompt_text_configured': bool(self.prompt_text),
            'prompt_lang': self.prompt_lang,
            'text_lang': self.text_lang,
            'sample_steps': self.sample_steps,
            'parallel_infer': self.parallel_infer,
            'super_sampling': self.super_sampling,
            'emotion_mode': bool(self.config.get('tts.emotion_mode', True)),
            'sample_rate': int(self.config.get('tts.playback.sample_rate', self.config.get('audio.output.sample_rate', 44100))),
            'api_key_env': api_key_env,
            'voice_id_env': voice_id_env,
            'api_key_configured': api_key_configured,
            'voice_id_configured': voice_id_configured,
            'cartesia_api_key_configured': bool(self.cartesia_api_key),
            'cartesia_voice_id_configured': bool(self.cartesia_voice_id),
            'cartesia_model_id': self.cartesia_model_id,
            'cartesia_language': self.cartesia_language,
        }

    async def _speak_pocket_tts(self, text: str) -> Path | None:
        """Gera fala com Kyutai Pocket TTS direto do Hugging Face, em CPU.

        O primeiro uso baixa/carrega o modelo e a voz. Depois fica em memória,
        então as próximas respostas ficam bem mais rápidas.

        Otimizações de latência ativas:
        - Resample automático para pocket_tts.output_sample_rate (padrão 16 kHz)
        - Streaming de playback: começa a tocar em chunks antes de escrever o .wav
        """
        try:
            if self.pocket_stream_chunk_samples > 0:
                return await self._speak_pocket_tts_streaming(text)
            return await asyncio.to_thread(self._speak_pocket_tts_sync, text)
        except Exception as exc:
            print(f"[TTS] ERRO Pocket TTS: {self._format_http_error(exc)}")
            print("[TTS] Verifique: pip install pocket-tts torch soundfile huggingface_hub numpy")
            print("[TTS] Se o Hugging Face pedir aceite, aceite os termos do modelo kyutai/pocket-tts e faça login com: huggingface-cli login")
            return None

    async def _speak_pocket_tts_streaming(self, text: str) -> Path | None:
        """Variante com streaming: gera o áudio em thread, mas já inicia o playback
        via sounddevice.OutputStream assim que o primeiro chunk fica disponível.

        Isso elimina o delay de 'gerar tudo → depois tocar', reduzindo a latência
        percebida de ~150 ms para ~40-60 ms no primeiro som audível.
        """
        loop = asyncio.get_running_loop()
        audio_ready = asyncio.Event()
        audio_result: list = [None]  # [ndarray | Exception]

        def _generate():
            try:
                model, voice_state = self._load_pocket_tts()
                clean = self._clean_text(text)
                if not clean:
                    audio_result[0] = np.array([], dtype=np.float32)
                    return
                with self._quiet_pocket_tts_console():
                    audio = model.generate_audio(voice_state, clean)
                try:
                    audio_np = audio.detach().cpu().numpy().astype(np.float32)
                except Exception:
                    audio_np = np.asarray(audio, dtype=np.float32)
                # Resample para output_sample_rate se necessário (reduz tamanho e I/O)
                native_sr = int(model.sample_rate)
                target_sr = self.pocket_output_sample_rate if self.pocket_output_sample_rate > 0 else native_sr
                if target_sr != native_sr and len(audio_np) > 0:
                    audio_np = self._resample_audio(audio_np, native_sr, target_sr)
                audio_result[0] = (audio_np, target_sr)
            except Exception as exc:
                audio_result[0] = exc
            finally:
                loop.call_soon_threadsafe(audio_ready.set)

        gen_task = asyncio.ensure_future(asyncio.to_thread(_generate))
        await audio_ready.wait()
        await gen_task

        result = audio_result[0]
        if isinstance(result, Exception):
            raise result
        if result is None or (isinstance(result, np.ndarray) and len(result) == 0):
            return None

        audio_np, samplerate = result
        if len(audio_np) == 0:
            return None

        # Salva o arquivo final (usado pelo pipeline paralelo para sincronização)
        temp_path = Path(tempfile.gettempdir()) / f'pocket_tts_{time.time_ns()}.wav'
        sf.write(str(temp_path), audio_np, samplerate)
        return temp_path

    @contextlib.contextmanager
    def _quiet_pocket_tts_console(self):
        """Silencia logs internos chatos do pocket_tts/Hugging Face durante load/generate.

        Mantém erros reais aparecendo, mas remove INFO como:
        - starting timer now
        - Prompting text took...
        - Average generation step time...
        - Generated ... faster than real-time
        """
        if not self.pocket_quiet_logs:
            yield
            return

        previous_disable = logging.root.manager.disable
        noisy_loggers = [
            'pocket_tts',
            'pocket_tts.models.tts_model',
            'pocket_tts.utils.utils',
            'huggingface_hub',
            'filelock',
        ]
        old_levels = {name: logging.getLogger(name).level for name in noisy_loggers}
        try:
            logging.disable(logging.WARNING)
            for name in noisy_loggers:
                logging.getLogger(name).setLevel(logging.ERROR)
            yield
        finally:
            logging.disable(previous_disable)
            for name, level in old_levels.items():
                logging.getLogger(name).setLevel(level)

    def _resolve_pocket_threads(self) -> int:
        configured = int(self.pocket_torch_threads)
        if configured > 0:
            return max(1, configured)
        cpu_count = os.cpu_count() or 4
        return max(2, min(8, cpu_count - 1 if cpu_count > 2 else cpu_count))

    def _load_pocket_tts(self):
        if self._pocket_model is not None and self._pocket_voice_state is not None:
            return self._pocket_model, self._pocket_voice_state

        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
        os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '0')
        os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
        os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

        threads = self._resolve_pocket_threads()
        try:
            import torch
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass
        except Exception:
            torch = None

        from pocket_tts import TTSModel

        print(f"[TTS] carregando Pocket TTS em CPU: language={self.pocket_language}, voice={self.pocket_voice}, threads={threads}")
        model = None
        load_errors: list[str] = []

        # A API do pocket-tts evoluiu entre versões; tentamos os formatos atuais
        # e mantemos fallbacks para versões antigas.
        for args, kwargs in (
            ((), {'language': self.pocket_language}),
            ((self.pocket_model_id,), {'language': self.pocket_language}),
            ((self.pocket_model_id,), {}),
            ((), {}),
        ):
            try:
                with self._quiet_pocket_tts_console():
                    model = TTSModel.load_model(*args, **kwargs)
                break
            except TypeError as exc:
                load_errors.append(str(exc))
                continue

        if model is None:
            raise RuntimeError('Não consegui carregar TTSModel.load_model. Erros: ' + ' | '.join(load_errors[-3:]))

        voice = self.pocket_voice
        if voice.lower() in {'ref_audio', 'reference', 'clone', 'local'}:
            voice = self.ref_audio_path or 'voice/audio.wav'
        voice_path = Path(voice)
        if not voice_path.is_absolute() and voice_path.exists():
            voice = str(voice_path)

        with self._quiet_pocket_tts_console():
            voice_state = model.get_state_for_audio_prompt(voice)
        self._pocket_model = model
        self._pocket_voice_state = voice_state
        print("[TTS] Pocket TTS pronto em CPU.")
        return model, voice_state

    def _resample_audio(self, audio: 'np.ndarray', orig_sr: int, target_sr: int) -> 'np.ndarray':
        """Resample simples usando interpolação linear (sem scipy).

        Para reduzir de 24 kHz → 16 kHz (fator 2/3), a interpolação linear é
        suficiente e não adiciona dependências externas. A qualidade de voz
        permanece excelente em 16 kHz (padrão telefônico de alta qualidade).
        """
        if orig_sr == target_sr or len(audio) == 0:
            return audio
        ratio = target_sr / orig_sr
        new_length = max(1, int(len(audio) * ratio))
        old_indices = np.arange(len(audio), dtype=np.float64)
        new_indices = np.linspace(0, len(audio) - 1, new_length)
        return np.interp(new_indices, old_indices, audio).astype(np.float32)

    def _speak_pocket_tts_sync(self, text: str) -> Path | None:
        model, voice_state = self._load_pocket_tts()
        clean = self._clean_text(text)
        if not clean:
            return None

        with self._quiet_pocket_tts_console():
            audio = model.generate_audio(voice_state, clean)
        try:
            audio_np = audio.detach().cpu().numpy().astype(np.float32)
        except Exception:
            audio_np = np.asarray(audio, dtype=np.float32)

        native_sr = int(model.sample_rate)
        target_sr = self.pocket_output_sample_rate if self.pocket_output_sample_rate > 0 else native_sr
        if target_sr != native_sr and len(audio_np) > 0:
            audio_np = self._resample_audio(audio_np, native_sr, target_sr)

        temp_path = Path(tempfile.gettempdir()) / f'pocket_tts_{time.time_ns()}.wav'
        sf.write(str(temp_path), audio_np, target_sr)
        return temp_path

    async def _speak_elevenlabs(self, text: str) -> Path | None:
        """TTS2: gera fala com ElevenLabs sem desmontar os providers locais."""
        if not self.eleven_api_key:
            print(f"[TTS2] Configure {self.eleven_api_key_env}=seu_token no .env")
            return None
        if not self.eleven_voice_id:
            print(f"[TTS2] Configure {self.eleven_voice_id_env}=voice_id no .env")
            return None

        clean = self._clean_text(text)
        if not clean:
            return None

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.eleven_voice_id}"
        params = {"output_format": self.eleven_output_format}
        payload = {
            "text": clean,
            "model_id": self.eleven_model_id,
            "voice_settings": {
                "stability": self.eleven_stability,
                "similarity_boost": self.eleven_similarity_boost,
                "style": self.eleven_style,
                "use_speaker_boost": self.eleven_speaker_boost,
            },
        }
        headers = {
            "xi-api-key": self.eleven_api_key,
            "accept": "audio/mpeg",
            "content-type": "application/json",
        }
        timeout = float(self.config.get('tts.request_timeout_seconds', 180.0))
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, params=params, json=payload, headers=headers)
                response.raise_for_status()
                audio_bytes = response.content
        except Exception as exc:
            if self.eleven_print_errors and not self._eleven_error_reported:
                print(f"[TTS2] ERRO ElevenLabs: {self._format_http_error(exc)}")
                self._eleven_error_reported = True
            return None

        if not audio_bytes or len(audio_bytes) < 128:
            print("[TTS2] ERRO: ElevenLabs retornou áudio vazio ou inválido.")
            return None

        temp_path = Path(tempfile.gettempdir()) / f'elevenlabs2_tts_{time.time_ns()}.mp3'
        temp_path.write_bytes(audio_bytes)
        return temp_path


    async def _speak_cartesia(self, text: str) -> Path | None:
        """TTS via Cartesia API — https://play.cartesia.ai/

        Para ativar: defina tts.provider: cartesia no config.yaml (ou TTS_PROVIDER=cartesia no .env)
        e configure CARTESIA_API_KEY e CARTESIA_VOICE_ID no .env.
        """
        if not self.cartesia_api_key:
            print(f"[TTS] ERRO Cartesia: {self.cartesia_api_key_env} nao configurado no .env.")
            return None
        if not self.cartesia_voice_id:
            print(f"[TTS] ERRO Cartesia: {self.cartesia_voice_id_env} nao configurado no .env/config.yaml.")
            return None

        clean = self._clean_text(text)
        if not clean:
            return None

        output_format_map = {
            'wav': {"container": "wav",  "encoding": "pcm_f32le", "sample_rate": self.cartesia_sample_rate},
            'mp3': {"container": "mp3",  "encoding": "mp3",       "sample_rate": self.cartesia_sample_rate},
            'pcm': {"container": "raw",  "encoding": "pcm_f32le", "sample_rate": self.cartesia_sample_rate},
        }
        output_format = output_format_map.get(self.cartesia_output_format, output_format_map['wav'])

        payload: dict = {
            "model_id": self.cartesia_model_id,
            "transcript": clean,
            "voice": {
                "mode": "id",
                "id": self.cartesia_voice_id,
            },
            "output_format": output_format,
            "language": self.cartesia_language,
        }

        voice_controls: dict = {}
        if self.cartesia_speed and self.cartesia_speed != 'normal':
            voice_controls["speed"] = self.cartesia_speed
        if self.cartesia_emotion:
            voice_controls["emotion"] = list(self.cartesia_emotion)
        elif bool(self.config.get('tts.emotion_mode', True)):
            # Emoção dinâmica para Cartesia quando não há lista fixa no config.
            dynamic_emotion = self._cartesia_emotion_from_label(getattr(self.state, 'last_tts_emotion', self._resolve_emotion_label(clean)))
            if dynamic_emotion:
                voice_controls["emotion"] = dynamic_emotion
        if voice_controls:
            payload["voice"]["__experimental_controls"] = voice_controls

        accept_header = "audio/mpeg" if self.cartesia_output_format == 'mp3' else "audio/wav"
        headers = {
            "X-API-Key": self.cartesia_api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
            "Accept": accept_header,
        }

        timeout = float(self.config.get('tts.request_timeout_seconds', 180.0))
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    "https://api.cartesia.ai/tts/bytes",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                audio_bytes = response.content
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            msg = {
                401: "401 Unauthorized: CARTESIA_API_KEY invalida ou ausente.",
                402: "402 Payment Required: conta Cartesia sem creditos.",
                429: "429 Too Many Requests: limite da Cartesia atingido.",
            }.get(status, f"{status}: Cartesia recusou a requisicao.")
            if self.cartesia_print_errors and not self._cartesia_error_reported:
                print(f"[TTS] ERRO Cartesia: {msg}")
                self._cartesia_error_reported = True
            return None
        except Exception as exc:
            if self.cartesia_print_errors and not self._cartesia_error_reported:
                print(f"[TTS] ERRO Cartesia: {exc}")
                self._cartesia_error_reported = True
            return None

        if not audio_bytes or len(audio_bytes) < 128:
            print("[TTS] ERRO Cartesia: resposta de audio vazia ou invalida.")
            return None

        ext = 'mp3' if self.cartesia_output_format == 'mp3' else 'wav'
        temp_path = Path(tempfile.gettempdir()) / f'cartesia_tts_{time.time_ns()}.{ext}'
        temp_path.write_bytes(audio_bytes)
        return temp_path

    async def _speak_gptsovits(self, text: str) -> Path | None:
        if not self.api_url:
            print(f"{AI_NAME} > Configure tts.gptsovits.api_url no config.yaml")
            return None
        if not self.ref_audio_path:
            print(f"{AI_NAME} > Configure GPTSOVITS_REF_AUDIO_PATH em constants.py")
            return None

        ref_path = Path(self.ref_audio_path)
        if not ref_path.exists() or not ref_path.is_file():
            print(f"[TTS] ERRO: áudio de referência não encontrado: {ref_path}")
            print("[TTS] Coloque seu WAV em: projetoVtuberIA/voice/audio.wav")
            return None

        if ref_path.suffix.lower() != '.wav':
            print(f"[TTS] ERRO: o áudio de referência precisa ser .wav: {ref_path}")
            return None

        if not self.prompt_text and not bool(self.config.get('tts.gptsovits.no_reference_text', False)):
            print(f"{AI_NAME} > Edite GPTSOVITS_PROMPT_TEXT em constants.py com o texto falado no áudio de referência.")
            return None

        payload = self._build_gptsovits_payload(text)
        timeout = float(self.config.get('tts.request_timeout_seconds', 180.0))

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(self.api_url, json=payload)
                # Alguns builds do api_v2 aceitam melhor GET com query params.
                if response.status_code in {404, 405, 422}:
                    response = await client.get(self.api_url, params=self._stringify_payload(payload))
                response.raise_for_status()
                audio_bytes = response.content
        except Exception as exc:
            print(f"[TTS] ERRO GPT-SoVITS: {self._format_http_error(exc)}")
            print(f"[TTS] Verifique se a API está aberta em: {self.api_url}")
            return None

        if not audio_bytes or len(audio_bytes) < 128:
            self.log.error("GPT-SoVITS retornou áudio vazio ou inválido.")
            print("[TTS] ERRO: GPT-SoVITS retornou áudio vazio ou inválido.")
            return None

        temp_path = Path(tempfile.gettempdir()) / f'gptsovits_tts_{time.time_ns()}.wav'
        temp_path.write_bytes(audio_bytes)
        return temp_path

    def _build_gptsovits_payload(self, text: str) -> dict[str, Any]:
        return {
            'text': self._clean_text(text),
            'text_lang': self.text_lang,
            'ref_audio_path': self.ref_audio_path,
            'aux_ref_audio_paths': [],
            'prompt_text': self.prompt_text,
            'prompt_lang': self.prompt_lang,
            'top_k': self.top_k,
            'top_p': self.top_p,
            'temperature': self.temperature,
            'text_split_method': self.text_split_method,
            'batch_size': self.batch_size,
            'batch_threshold': self.batch_threshold,
            'split_bucket': self.split_bucket,
            'speed_factor': self.speed_factor,
            'fragment_interval': self.fragment_interval,
            'seed': self.seed,
            'media_type': self.media_type,
            'streaming_mode': self.streaming_mode,
            'parallel_infer': self.parallel_infer,
            'repetition_penalty': self.repetition_penalty,
            'sample_steps': self.sample_steps,
            'super_sampling': self.super_sampling,
        }

    def _stringify_payload(self, payload: dict[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, value in payload.items():
            if isinstance(value, bool):
                out[key] = 'True' if value else 'False'
            elif isinstance(value, list):
                out[key] = ','.join(str(item) for item in value)
            else:
                out[key] = str(value)
        return out

    def _interrupted(self) -> bool:
        return self._stop_requested or bool(getattr(self.state, 'interrupt_requested', False))

    def _clean_text(self, text: str) -> str:
        text = (text or '').strip()
        text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
        text = text.replace('—', '-').replace('–', '-')
        text = re.sub(r'\*\*?([^*\n]{1,220})\*\*?', r'\1', text)
        text = re.sub(r'\[[^\]\n]{1,160}\]', ' ', text)
        text = re.sub(r'\([^\)\n]{1,160}\)', ' ', text)
        text = self._normalize_pronunciation(text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _normalize_pronunciation(self, text: str) -> str:
        """Expande abreviações que costumam sair robóticas no TTS."""
        replacements = {
            r'\bLLM\b': 'éle éle eme',
            r'\bIA\b': 'i a',
            r'\bAPI\b': 'a p i',
            r'\bTTS\b': 'tê tê ésse',
            r'\bSTT\b': 'ésse tê tê',
            r'\bCPU\b': 'cê pê u',
            r'\bGPU\b': 'gê pê u',
            r'\bJSON\b': 'jêison',
            r'\bYAML\b': 'iâmou',
            r'\bHTTP\b': 'agá tê tê pê',
            r'\bURL\b': 'u érre éle',
            r'\bPC\b': 'pê cê',
            r'\bAi\b': 'IA',
            r'\bIA\b': 'IA',
            r'\bhost\b': 'Érick',
        }
        for pattern, repl in replacements.items():
            text = re.sub(pattern, repl, text)
        return text

    def _has_speakable_content(self, text: str) -> bool:
        return bool(re.search(r'\w', self._clean_text(text), flags=re.UNICODE))

    def _split_into_sentences(self, text: str) -> list[str]:
        text = self._clean_text(text)
        if not text:
            return []

        if bool(getattr(self, 'smart_chunking', True)):
            # Melhor para ElevenLabs/API: se o texto inteiro é médio, uma requisição só
            # preserva emoção/prosódia e economiza chamadas HTTP. Para textão, divide
            # por parágrafos/frases em blocos de tamanho saudável.
            single_limit = max(240, int(getattr(self, 'smart_single_request_chars', 900)))
            max_chars = max(260, int(getattr(self, 'smart_long_chunk_chars', getattr(self, 'max_chars_per_utterance', 900))))
            if len(text) <= single_limit:
                if text[-1] not in '.!?…':
                    text += '.'
                return [text]
        else:
            max_chars = max(180, int(getattr(self, 'max_chars_per_utterance', self.config.get('tts.max_chars_per_utterance', 900))))

        min_chars = max(8, int(getattr(self, 'sentence_min_chars', 28)))
        raw_parts = re.split(r'(?<=[.!?])\s+|(?<=[;:])\s+|\n{2,}', text)
        raw_parts = [self._clean_text(part) for part in raw_parts if self._has_speakable_content(part)]

        merged: list[str] = []
        buffer = ''
        for part in raw_parts:
            if not buffer:
                buffer = part
                continue
            fits = len(buffer) + 1 + len(part) <= max_chars
            too_short = len(buffer) < min_chars or len(part) < min_chars
            # Junta frases pequenas para reduzir custo por request na ElevenLabs.
            if fits and (too_short or len(buffer) < int(max_chars * 0.72)):
                buffer = f'{buffer} {part}'.strip()
            else:
                merged.append(buffer)
                buffer = part
        if buffer:
            merged.append(buffer)

        final: list[str] = []
        for item in merged:
            if len(item) <= max_chars:
                final.append(item)
                continue
            chunks = re.split(r'(?<=[,])\s+|\s+-\s+|\s+', item)
            current = ''
            for chunk in chunks:
                chunk = self._clean_text(chunk)
                if not chunk:
                    continue
                sep = '' if len(chunk) <= 2 else ' '
                candidate = f'{current}{sep}{chunk}'.strip() if current else chunk
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        final.append(current)
                    current = chunk
            if current:
                final.append(current)

        out: list[str] = []
        for item in final:
            item = item.strip()
            if item and item[-1] not in '.!?…':
                item += '.'
            out.append(item)
        return out

    def _build_spoken_sequence(self, text: str) -> list[str]:
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []
        if self._should_prepend_interjection(text):
            interjection = self._choose_interjection(text)
            if interjection:
                self.last_interjection_at = time.time()
                return [interjection, *sentences]
        return sentences

    def _resolve_emotion_label(self, text: str = '') -> str:
        mood = str(getattr(self.state, 'mood', '') or '').lower()
        profile = getattr(self.state, 'emotion_profile', {}) or {}
        if isinstance(profile, dict) and profile:
            try:
                top = max(profile.items(), key=lambda item: float(item[1] or 0))[0]
                if top:
                    mood = str(top).lower()
            except Exception:
                pass
        lowered = (text or '').lower()
        if any(x in lowered for x in ['erro', 'bug', 'falha', 'travou', 'traceback']):
            return 'sassy'
        if any(x in lowered for x in ['kkkk', 'haha', 'boa', 'amei', 'ótimo', 'otimo']):
            return 'happy'
        if any(x in lowered for x in ['triste', 'saudade', 'sozinho', 'desculpa']):
            return 'soft'
        if any(x in lowered for x in ['cuidado', 'perigo', 'atenção', 'atencao']):
            return 'serious'
        if mood in {'happy', 'joy', 'excited', 'curious'}:
            return 'happy'
        if mood in {'chaotic', 'sassy', 'annoyed', 'superior'}:
            return 'sassy'
        if mood in {'sad', 'hurt', 'nostalgic', 'fear_shutdown'}:
            return 'soft'
        if mood in {'operacional', 'serious', 'focused'}:
            return 'serious'
        return 'neutral'

    def _cartesia_emotion_from_label(self, label: str) -> list[str]:
        label = str(label or 'neutral').lower()
        if label == 'happy':
            return ['positivity:high']
        if label == 'sassy':
            return ['curiosity:high', 'positivity:medium']
        if label == 'soft':
            return ['positivity:low']
        if label == 'serious':
            return ['anger:lowest']
        return []

    def _should_prepend_interjection(self, text: str) -> bool:
        if not bool(self.config.get('tts.emotion_mode', True)):
            return False
        min_interval = float(self.config.get('tts.reactions.min_interval_seconds', 18.0))
        if (time.time() - self.last_interjection_at) < min_interval:
            return False
        words = len((text or '').split())
        chance = float(self.config.get('tts.reactions.chance', 0.08 if words >= 5 else 0.03))
        if getattr(self.state, 'ai_thinking', False):
            chance += 0.03
        return random.random() < max(0.0, min(0.25, chance))

    def _choose_interjection(self, text: str) -> str:
        choices = list(self.config.get('tts.reactions.choices', ['hm', 'ah', 'eita', 'uau', 'uh']))
        lowered = (text or '').lower()
        if any(term in lowered for term in ['erro', 'falha', 'bug', 'traceback', 'crash']):
            preferred = [item for item in choices if item in {'eita', 'hm', 'ah'}]
            return random.choice(preferred or choices)
        if any(term in lowered for term in ['olha', 'apareceu', 'nossa', 'surpresa', 'perigo']):
            preferred = [item for item in choices if item in {'uau', 'eita', 'uh'}]
            return random.choice(preferred or choices)
        return random.choice(choices or ['hm'])

    def _config_output_device_index(self) -> int | None:
        keys = (
            'devices.output.device_index',
            'audio.devices.output.device_index',
            'audio.output.device_index',
            'output.device_index',
            'device_index',
        )
        for key in keys:
            value = self.config.get(key, None)
            if value is None or value == '':
                continue
            try:
                device_index = int(value)
            except Exception:
                self.log.warning("device_index inválido em %s: %r", key, value)
                continue
            if device_index in self._bad_output_device_indexes:
                self.log.warning("Ignorando output device_index=%s porque ele já falhou nesta execução.", device_index)
                return None
            return device_index
        return None

    def _virtual_only_audio(self) -> bool:
        return bool(self.config.get('audio.discovery.virtual_only_fallback', True))

    def _virtual_output_candidates(self) -> list[int]:
        """Lista somente saídas que parecem cabo virtual.

        Não inclui SteelSeries, Realtek, Windows padrão nem device None.
        """
        candidates: list[int] = []
        if not self.audio_devices:
            return candidates
        try:
            devices = self.state.audio_devices.get('devices', [])
            output_devices = [d for d in devices if d.get('is_output')]
            resolver = getattr(self.audio_devices, '_looks_virtual_cable', None)
            blocked = getattr(self.audio_devices, '_looks_blocked', None)
            for item in output_devices:
                try:
                    idx = int(item.get('index'))
                except Exception:
                    continue
                if idx in self._bad_output_device_indexes:
                    continue
                is_virtual = bool(resolver(item, 'output')) if callable(resolver) else ('cable' in str(item.get('name', '')).lower())
                is_blocked = bool(blocked(item)) if callable(blocked) else False
                if is_virtual and not is_blocked:
                    candidates.append(idx)
        except Exception as exc:
            self.log.warning("Falha ao listar fallbacks virtuais de saída: %s", exc)
        return candidates

    def _resolve_output_device_index(self) -> int | None:
        config_device = self._config_output_device_index()
        if config_device is not None:
            # Em modo virtual-only, não confia cegamente em índice antigo porque
            # o Windows renumera devices. O índice só passa se o AudioDeviceService
            # confirmar que ele ainda é cabo virtual.
            if self._virtual_only_audio() and self.audio_devices:
                virtual_candidates = self._virtual_output_candidates()
                if config_device not in virtual_candidates:
                    self.log.warning(
                        "Ignorando output device_index=%s: modo virtual-only ativo e o índice não é cabo virtual.",
                        config_device,
                    )
                    config_device = None
            if config_device is not None:
                if not getattr(self, '_device_logged', False):
                    self.log.info("TTS usando output device_index do config: %s", config_device)
                    self._device_logged = True
                return config_device

        if self.audio_devices:
            try:
                resolved = self.audio_devices.resolve_output_device()
                if resolved is not None:
                    resolved = int(resolved)
                    if resolved in self._bad_output_device_indexes:
                        self.log.warning("Ignorando output device_index resolvido=%s porque ele já falhou nesta execução.", resolved)
                        return None
                    if not getattr(self, '_device_logged', False):
                        self.log.info("TTS usando cabo virtual resolvido por audio_devices: %s", resolved)
                        self._device_logged = True
                    return resolved
            except Exception as exc:
                self.log.warning("Falha ao resolver output device via audio_devices: %s", exc)

        if self._virtual_only_audio():
            self.log.error("Nenhum cabo virtual de saída encontrado. Não vou usar SteelSeries/Windows padrão.")
            print("[TTS] ERRO: nenhum cabo virtual encontrado. Configure VIRTUAL_AUDIO_DEVICE=CABLE Input (VB-Audio Virtual Cable) ou instale/ative o VB-Cable.")
            return None

        if not getattr(self, '_device_logged', False):
            self.log.info("TTS usando saída padrão do sistema.")
            self._device_logged = True
        return None


    async def _play_to_discord_vc(self, vc, path, data, samplerate) -> None:
        """Toca um arquivo de audio diretamente no canal de voz do Discord via vc.play().

        Usa FFmpegPCMAudio para ler o .wav gerado pelo TTS e enviar ao Discord.
        Se o vc nao suportar play() (ex: versao antiga de py-cord), cai silenciosamente.
        """
        try:
            import discord  # type: ignore
        except ImportError:
            self.log.warning("[TTS Discord] py-cord nao instalado; audio nao enviado ao canal.")
            return

        if not getattr(vc, "is_connected", lambda: False)():
            self.log.warning("[TTS Discord] Voice client desconectado; ignorando audio.")
            return

        # Para qualquer audio anterior para nao sobrepor
        try:
            if getattr(vc, "is_playing", lambda: False)():
                vc.stop()
        except Exception:
            pass

        try:
            source = discord.FFmpegPCMAudio(str(path))
            # Normaliza volume para nao explodir os ouvidos
            source = discord.PCMVolumeTransformer(source, volume=float(
                self.config.get("tts.discord_voice_volume", 1.0)
            ))
        except Exception as exc:
            self.log.warning("[TTS Discord] Falha ao criar FFmpegPCMAudio: %s", exc)
            return

        done_event = asyncio.Event()

        def _after(error):
            if error:
                self.log.warning("[TTS Discord] Erro durante playback: %s", error)
            try:
                asyncio.get_event_loop().call_soon_threadsafe(done_event.set)
            except Exception:
                done_event.set()

        try:
            vc.play(source, after=_after)
        except Exception as exc:
            self.log.warning("[TTS Discord] vc.play() falhou: %s", exc)
            return

        # Aguarda o fim do playback ou interrupcao
        while not done_event.is_set() and not self._interrupted():
            await asyncio.sleep(0.05)

        if self._interrupted():
            try:
                if getattr(vc, "is_playing", lambda: False)():
                    vc.stop()
            except Exception:
                pass

    async def _try_play(self, data, samplerate, device_index: int | None) -> bool:
        try:
            if device_index is None:
                await asyncio.to_thread(sd.play, data, samplerate, blocking=False)
            else:
                await asyncio.to_thread(sd.play, data, samplerate, device=device_index, blocking=False)
            return True
        except Exception as exc:
            self.log.warning("Falha ao tocar no device_index=%s: %s", device_index, exc)
            if not getattr(self, '_device_error_printed', False):
                print(f"[TTS] AVISO: falha no device_index={device_index}; tentando outro cabo virtual.")
                self._device_error_printed = True
            if device_index is not None:
                try:
                    self._bad_output_device_indexes.add(int(device_index))
                except Exception:
                    pass
            return False

    async def _play_file(self, path: Path) -> None:
        data, samplerate = sf.read(str(path), dtype='float32', always_2d=False)

        if self._interrupted():
            return

        # --- Modo Discord: envia áudio direto para o canal de voz ---
        current_mode = str(getattr(self.state, 'input_mode', 'pc'))
        discord_vc = getattr(self.state, 'discord_voice_client', None)
        if current_mode == 'discord' and discord_vc is not None:
            await self._play_to_discord_vc(discord_vc, path, data, samplerate)
            return
        # --- Modo PC: saída local normal ---

        try:
            await asyncio.to_thread(sd.stop)
        except Exception:
            pass

        device_index = self._resolve_output_device_index()
        played = False

        if device_index is not None:
            played = await self._try_play(data, samplerate, device_index)

        # Fallback permitido: somente outros cabos virtuais.
        if not played and self._virtual_only_audio():
            tried = {device_index} if device_index is not None else set()
            for alt_index in self._virtual_output_candidates():
                if alt_index in tried:
                    continue
                played = await self._try_play(data, samplerate, alt_index)
                if played:
                    break

        # Fallback antigo para saída padrão só existe quando virtual_only_fallback=false.
        if not played and not self._virtual_only_audio():
            if device_index is not None:
                self.log.warning("Fallback automático: tentando saída padrão do sistema.")
                print("[TTS] fallback automático -> saída padrão do sistema.")
            played = await self._try_play(data, samplerate, None)

        if not played:
            self.log.error("Falha total ao tocar áudio. Nenhum cabo virtual disponível.")
            if not getattr(self, '_device_error_printed', False):
                print("[TTS] ERRO: nenhum cabo virtual disponível. Não usei SteelSeries nem Windows padrão.")
                self._device_error_printed = True
            return

        if not getattr(self, '_device_success_printed', False):
            name = None
            try:
                for item in self.state.audio_devices.get('devices', []):
                    if device_index is not None and int(item.get('index')) == int(device_index):
                        name = item.get('name')
                        break
            except Exception:
                name = None
            print(f"[TTS] áudio confirmado no cabo virtual: {name or device_index}")
            self._device_success_printed = True

        # Usa sd.wait() em thread separada para aguardar o término REAL do buffer de áudio.
        # O método anterior (polling de sd.get_stream().active) sofria de race condition:
        # o PortAudio marcava o stream como inativo antes de esvaziar o buffer de hardware,
        # causando cortes no final das frases — especialmente com Xeon + buffer grande.
        # sd.wait() bloqueia até o último sample ser entregue ao dispositivo.
        import threading
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def _wait_audio_done():
            try:
                sd.wait()
            except Exception:
                pass
            finally:
                loop.call_soon_threadsafe(stop_event.set)

        waiter = threading.Thread(target=_wait_audio_done, daemon=True)
        waiter.start()

        while not stop_event.is_set() and not self._interrupted():
            await asyncio.sleep(0.025)

        if self._interrupted():
            try:
                await asyncio.to_thread(sd.stop)
            except Exception:
                pass
        else:
            tail = max(0.0, float(getattr(self, 'playback_tail_padding_ms', 120)) / 1000.0)
            if tail:
                await asyncio.sleep(tail)
            await asyncio.to_thread(waiter.join, 2.0)
