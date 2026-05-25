from __future__ import annotations

import asyncio
import logging
import os
import queue
import random
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pygame
import pyaudio

try:
    import sounddevice as sd
except Exception:  # fallback defensivo
    sd = None  # type: ignore

from constants import EVENT_TTS_DONE, EVENT_TTS_START


class TTS2Service:
    """TTS2 separado de alta qualidade.

    Não mexe no services/tts.py antigo. Este arquivo concentra apenas o TTS2.

    Engines disponíveis:
      - cartesia  -> recomendado para voz mais natural/limpa, inspirado no projeto Aiko.
      - elevenlabs -> mantém ElevenLabs, com settings emocionais e playback melhorado.

    Config principal:
      tts:
        provider: tts2
        tts2:
          engine: cartesia
    """

    def __init__(self, config, state, event_bus, audio_devices=None, vtube_studio=None) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.audio_devices = audio_devices
        self.vtube_studio = vtube_studio
        self.log = logging.getLogger("tts2")

        self.engine = self._get_config_str("tts.tts2.engine", self._get_config_str("tts2.engine", "cartesia")).lower()
        if self.engine in {"eleven", "eleven_labs", "elevenlabs2"}:
            self.engine = "elevenlabs"
        if self.engine not in {"cartesia", "elevenlabs"}:
            print(f"[TTS2] engine '{self.engine}' desconhecida. Usando cartesia.")
            self.engine = "cartesia"

        # Cartesia — lógica inspirada no projeto Aiko: sonic-3 + wav pcm_f32le 44.1kHz.
        self.cartesia_api_key_env = self._get_config_str("tts.cartesia.api_key_env", "CARTESIA_API_KEY")
        self.cartesia_voice_id_env = self._get_config_str("tts.cartesia.voice_id_env", "CARTESIA_VOICE_ID")
        self.cartesia_api_key = (os.getenv(self.cartesia_api_key_env) or "").strip()
        self.cartesia_voice_id = (os.getenv(self.cartesia_voice_id_env) or self._get_config_str("tts.cartesia.voice_id", "840adfc5-1e97-4c89-952c-af6dc0e6fee1")).strip()
        self.cartesia_model_id = self._get_config_str("tts.cartesia.model_id", "sonic-3")
        self.cartesia_language = self._get_config_str("tts.cartesia.language", "pt")
        self.cartesia_output_format = self._get_config_str("tts.cartesia.output_format", "wav").lower()
        self.cartesia_sample_rate = int(config.get("tts.cartesia.sample_rate", 44100))
        self.cartesia_speed = self._get_config_str("tts.cartesia.speed", "normal")
        self.cartesia_print_errors = bool(config.get("tts.cartesia.print_errors", True))

        # ElevenLabs — separado, sem juntar com services/tts.py.
        self.eleven_api_key_env = self._get_config_str("tts.elevenlabs.api_key_env", "ELEVENLABS_API_KEY")
        self.eleven_voice_id_env = self._get_config_str("tts.elevenlabs.voice_id_env", "ELEVENLABS_VOICE_ID")
        self.eleven_api_key = (os.getenv(self.eleven_api_key_env) or "").strip()
        self.eleven_voice_id = (os.getenv(self.eleven_voice_id_env) or self._get_config_str("tts.elevenlabs.voice_id", "")).strip()
        self.eleven_model_id = self._get_config_str("tts.elevenlabs.model_id", "eleven_multilingual_v2")
        self.eleven_output_format = self._get_config_str("tts.elevenlabs.output_format", "mp3_44100_128")
        self.eleven_stability = float(config.get("tts.elevenlabs.stability", 0.38))
        self.eleven_similarity_boost = float(config.get("tts.elevenlabs.similarity_boost", 0.86))
        self.eleven_style = float(config.get("tts.elevenlabs.style", 0.62))
        self.eleven_speaker_boost = bool(config.get("tts.elevenlabs.use_speaker_boost", True))
        self.eleven_print_errors = bool(config.get("tts.elevenlabs.print_errors", True))

        self.timeout = float(config.get("tts.request_timeout_seconds", 80.0))
        self.emotion_mode = bool(config.get("tts.emotion_mode", True))
        self.auto_play = bool(config.get("tts.auto_play", config.get("audio.output.auto_play", True)))
        self.max_chars_per_utterance = int(config.get("tts.max_chars_per_utterance", 260))
        self.playback_tail_padding_ms = int(config.get("tts.playback.tail_padding_ms", 250))

        self._speaking_lock = asyncio.Lock()
        self._stop_requested = False
        self._bad_output_device_indexes: set[int] = set()
        self._device_logged = False
        self._device_success_printed = False
        self._device_error_printed = False
        self._pygame_warning_printed = False
        self._pygame_device_name: str | None = None
        self._pygame_ready = False

        self.audio_queue: queue.Queue[tuple[int, str, Path]] = queue.Queue()
        self.producer_done = False
        self._last_error_cartesia = False
        self._last_error_eleven = False

        self._init_pygame_mixer()
        self._print_startup_status()

    def _get_config_str(self, key: str, default: object = "") -> str:
        value = self.config.get(key, None)
        if value is None or str(value).strip() == "":
            return str(default).strip()
        return str(value).strip()

    def _print_startup_status(self) -> None:
        if self.engine == "cartesia":
            if not self.cartesia_api_key:
                print(f"[TTS2] ERRO: {self.cartesia_api_key_env} não configurado no .env.")
            else:
                print(f"[TTS2] pronto: Cartesia {self.cartesia_model_id}, wav {self.cartesia_sample_rate}Hz.")
        else:
            if not self.eleven_api_key:
                print(f"[TTS2] ERRO: {self.eleven_api_key_env} não configurado no .env.")
            elif not self.eleven_voice_id:
                print(f"[TTS2] ERRO: {self.eleven_voice_id_env} não configurado no .env/config.yaml.")
            else:
                print(f"[TTS2] pronto: ElevenLabs {self.eleven_model_id}, voice={self.eleven_voice_id[:6]}***.")

    # ------------------------------------------------------------------
    # Controle público
    # ------------------------------------------------------------------
    def interrupt(self) -> None:
        self._stop_requested = True
        try:
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    stop = interrupt
    stop_current = interrupt
    cancel = interrupt
    cancel_current = interrupt
    shutdown_playback = interrupt

    def _interrupted(self) -> bool:
        return bool(self._stop_requested)

    async def speak(self, text: str) -> Path | None:
        self._stop_requested = False
        clean = self._clean_text(text)
        if not clean:
            return None

        async with self._speaking_lock:
            await self.event_bus.publish(EVENT_TTS_START, {"text": clean, "provider": "tts2", "engine": self.engine})
            if self.vtube_studio and self.config.get("vtube_studio.send_hotkeys_on_state", True):
                await self.vtube_studio.trigger_hotkey(self.config.get("vtube_studio.hotkeys.on_speaking_start", ""))

            last_path: Path | None = None
            temp_files: list[Path] = []
            try:
                emotion = self._resolve_emotion(clean)
                setattr(self.state, "last_tts_emotion", emotion)
                parts = self._split_into_sentences(self._shape_text_for_voice(clean, emotion))
                if not parts:
                    return None

                # Aiko-style: gera a próxima sentença enquanto toca a atual.
                if len(parts) == 1:
                    path = await self._generate_audio(parts[0], emotion)
                    if path:
                        temp_files.append(path)
                        last_path = path
                        if self.auto_play and not self._interrupted():
                            await self._play_file(path)
                    return last_path

                self.audio_queue = queue.Queue()
                self.producer_done = False
                producer = threading.Thread(target=self._producer_worker_sync, args=(parts, emotion), daemon=True)
                producer.start()

                while not self._interrupted():
                    try:
                        idx, sentence, path = self.audio_queue.get(timeout=0.15)
                    except queue.Empty:
                        if self.producer_done and self.audio_queue.empty():
                            break
                        continue
                    temp_files.append(path)
                    last_path = path
                    if self.auto_play and not self._interrupted():
                        await self._play_file(path)

                producer.join(timeout=1.0)
                return last_path
            finally:
                if self.vtube_studio and self.config.get("vtube_studio.send_hotkeys_on_state", True):
                    await self.vtube_studio.trigger_hotkey(self.config.get("vtube_studio.hotkeys.on_speaking_stop", ""))
                await self.event_bus.publish(EVENT_TTS_DONE, {"text": clean, "path": str(last_path) if last_path else None, "provider": "tts2", "engine": self.engine})
                if bool(self.config.get("tts.tts2.cleanup_temp_files", True)):
                    for path in temp_files:
                        self._safe_delete_file(path)

    def _producer_worker_sync(self, parts: list[str], emotion: str) -> None:
        try:
            for idx, part in enumerate(parts):
                if self._interrupted():
                    break
                path = asyncio.run(self._generate_audio(part, emotion))
                if path and path.exists() and path.stat().st_size > 128:
                    self.audio_queue.put((idx, part, path))
        except Exception as exc:
            print(f"[TTS2] producer erro: {exc}")
        finally:
            self.producer_done = True

    async def _generate_audio(self, text: str, emotion: str) -> Path | None:
        if self.engine == "cartesia":
            return await self._generate_cartesia(text, emotion)
        return await self._generate_elevenlabs(text, emotion)

    # ------------------------------------------------------------------
    # Cartesia / ElevenLabs
    # ------------------------------------------------------------------
    async def _generate_cartesia(self, text: str, emotion: str) -> Path | None:
        if not self.cartesia_api_key:
            return None
        output_format_map = {
            "wav": {"container": "wav", "encoding": "pcm_f32le", "sample_rate": self.cartesia_sample_rate},
            "mp3": {"container": "mp3", "encoding": "mp3", "sample_rate": self.cartesia_sample_rate},
        }
        output_format = output_format_map.get(self.cartesia_output_format, output_format_map["wav"])
        payload: dict[str, Any] = {
            "model_id": self.cartesia_model_id,
            "transcript": text,
            "voice": {"mode": "id", "id": self.cartesia_voice_id},
            "output_format": output_format,
            "language": self.cartesia_language,
        }
        controls: dict[str, Any] = {}
        if self.cartesia_speed and self.cartesia_speed != "normal":
            controls["speed"] = self.cartesia_speed
        dynamic_emotion = self._cartesia_emotion_from_label(emotion)
        if dynamic_emotion:
            controls["emotion"] = dynamic_emotion
        if controls:
            payload["voice"]["__experimental_controls"] = controls

        headers = {
            "X-API-Key": self.cartesia_api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
            "Accept": "audio/mpeg" if self.cartesia_output_format == "mp3" else "audio/wav",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post("https://api.cartesia.ai/tts/bytes", json=payload, headers=headers)
                response.raise_for_status()
                audio_bytes = response.content
        except Exception as exc:
            if self.cartesia_print_errors and not self._last_error_cartesia:
                print(f"[TTS2] ERRO Cartesia: {self._format_http_error(exc, 'Cartesia')}")
                self._last_error_cartesia = True
            return None
        if not audio_bytes or len(audio_bytes) < 128:
            print("[TTS2] ERRO: Cartesia retornou áudio vazio.")
            return None
        ext = "mp3" if self.cartesia_output_format == "mp3" else "wav"
        path = Path(tempfile.gettempdir()) / f"tts2_cartesia_{time.time_ns()}.{ext}"
        path.write_bytes(audio_bytes)
        return path

    async def _generate_elevenlabs(self, text: str, emotion: str) -> Path | None:
        if not self.eleven_api_key or not self.eleven_voice_id:
            return None
        settings = self._eleven_voice_settings_for_emotion(emotion)
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.eleven_voice_id}"
        params = {"output_format": self.eleven_output_format}
        payload = {"text": text, "model_id": self.eleven_model_id, "voice_settings": settings}
        headers = {"xi-api-key": self.eleven_api_key, "accept": "audio/mpeg", "content-type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, params=params, json=payload, headers=headers)
                response.raise_for_status()
                audio_bytes = response.content
        except Exception as exc:
            if self.eleven_print_errors and not self._last_error_eleven:
                print(f"[TTS2] ERRO ElevenLabs: {self._format_http_error(exc, 'ElevenLabs')}")
                self._last_error_eleven = True
            return None
        if not audio_bytes or len(audio_bytes) < 128:
            print("[TTS2] ERRO: ElevenLabs retornou áudio vazio.")
            return None
        path = Path(tempfile.gettempdir()) / f"tts2_elevenlabs_{time.time_ns()}.mp3"
        path.write_bytes(audio_bytes)
        return path

    def _format_http_error(self, exc: Exception, provider: str) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            if status == 401:
                return f"401 Unauthorized: token {provider} inválido/ausente."
            if status == 402:
                return f"402 Payment Required: sem créditos/plano suficiente no {provider}."
            if status == 429:
                return f"429 Too Many Requests: limite do {provider} atingido."
            return f"{status}: {exc.response.text[:180]}"
        return str(exc)

    # ------------------------------------------------------------------
    # Emoção / texto
    # ------------------------------------------------------------------
    def _resolve_emotion(self, text: str) -> str:
        mood = str(getattr(self.state, "mood", "") or "").lower()
        profile = getattr(self.state, "emotion_profile", {}) or {}
        if isinstance(profile, dict) and profile:
            try:
                top = max(profile.items(), key=lambda item: float(item[1] or 0))[0]
                if top:
                    mood = str(top).lower()
            except Exception:
                pass
        lowered = text.lower()
        if any(x in lowered for x in ["kkkk", "haha", "boa", "amei", "ótimo", "otimo", "uau"]):
            return "happy"
        if any(x in lowered for x in ["erro", "bug", "falha", "travou", "traceback", "kkkkk", "ué", "zoar"]):
            return "sassy"
        if any(x in lowered for x in ["triste", "saudade", "sozinho", "desculpa", "calma"]):
            return "soft"
        if any(x in lowered for x in ["cuidado", "perigo", "atenção", "atencao", "sério", "serio"]):
            return "serious"
        if mood in {"happy", "joy", "excited", "curious"}:
            return "happy"
        if mood in {"chaotic", "sassy", "annoyed", "superior"}:
            return "sassy"
        if mood in {"sad", "hurt", "nostalgic", "fear_shutdown"}:
            return "soft"
        if mood in {"operacional", "serious", "focused"}:
            return "serious"
        return "neutral"

    def _shape_text_for_voice(self, text: str, emotion: str) -> str:
        # Pequenas mudanças de pontuação ajudam muito mais que tentar mandar "emoção" textual.
        text = self._clean_text(text)
        if not self.emotion_mode:
            return text
        if emotion == "happy" and not re.search(r"[!?…]$", text):
            return text + "!"
        if emotion == "sassy":
            text = re.sub(r"\bcalma\b", "calma aí", text, flags=re.I)
            if not re.search(r"[!?…]$", text):
                return text + "..."
        if emotion == "soft":
            text = text.replace("!", ".")
        return text

    def _cartesia_emotion_from_label(self, label: str) -> list[str] | None:
        if not self.emotion_mode:
            return None
        return {
            "happy": ["positivity:high", "curiosity"],
            "sassy": ["curiosity", "positivity:low"],
            "soft": ["sadness:low", "positivity:low"],
            "serious": ["anger:lowest", "positivity:low"],
        }.get(label)

    def _eleven_voice_settings_for_emotion(self, emotion: str) -> dict[str, Any]:
        stability = self.eleven_stability
        similarity = self.eleven_similarity_boost
        style = self.eleven_style
        if self.emotion_mode:
            if emotion == "happy":
                stability = 0.42
                style = max(style, 0.68)
            elif emotion == "sassy":
                stability = 0.32
                style = max(style, 0.75)
            elif emotion == "soft":
                stability = 0.62
                style = 0.38
            elif emotion == "serious":
                stability = 0.70
                style = 0.30
        return {
            "stability": round(max(0.0, min(1.0, stability)), 2),
            "similarity_boost": round(max(0.0, min(1.0, similarity)), 2),
            "style": round(max(0.0, min(1.0, style)), 2),
            "use_speaker_boost": self.eleven_speaker_boost,
        }

    def _clean_text(self, text: str) -> str:
        text = str(text or "")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S)
        text = re.sub(r"\[interrompida por .*?\]", "", text, flags=re.I)
        text = re.sub(r"\[[A-Z_ ]{2,}\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _split_into_sentences(self, text: str) -> list[str]:
        text = self._clean_text(text)
        if not text:
            return []
        parts = re.split(r"(?<=[.!?…])\s+", text)
        parts = [self._clean_text(p) for p in parts if self._clean_text(p)]
        if not parts:
            return [text]

        merged: list[str] = []
        buffer = ""
        for part in parts:
            if not buffer:
                buffer = part
                continue
            if len(buffer.split()) < 4 or len(part.split()) < 3 or len(buffer) + len(part) < 90:
                buffer = f"{buffer} {part}".strip()
            else:
                merged.append(buffer)
                buffer = part
        if buffer:
            merged.append(buffer)

        final: list[str] = []
        for chunk in merged:
            if len(chunk) <= self.max_chars_per_utterance:
                final.append(chunk)
                continue
            tmp = ""
            for piece in re.split(r"([,;:]\s+)", chunk):
                piece = piece.strip()
                if not piece:
                    continue
                if tmp and len(tmp) + len(piece) + 1 > self.max_chars_per_utterance:
                    final.append(tmp.strip())
                    tmp = piece
                else:
                    tmp = f"{tmp} {piece}".strip()
            if tmp:
                final.append(tmp.strip())
        return final or [text]

    # ------------------------------------------------------------------
    # Dispositivo / playback
    # ------------------------------------------------------------------
    def _virtual_only_audio(self) -> bool:
        return bool(self.config.get("audio.discovery.virtual_only_fallback", True))

    def _config_output_device_index(self) -> int | None:
        for key in ("devices.output.device_index", "audio.devices.output.device_index", "audio.output.device_index"):
            value = self.config.get(key, None)
            if value is None or value == "":
                continue
            try:
                idx = int(value)
            except Exception:
                continue
            if idx not in self._bad_output_device_indexes:
                return idx
        return None

    def _virtual_output_candidates(self) -> list[int]:
        if not self.audio_devices:
            return []
        candidates: list[int] = []
        try:
            devices = self.state.audio_devices.get("devices", [])
            resolver = getattr(self.audio_devices, "_looks_virtual_cable", None)
            blocked = getattr(self.audio_devices, "_looks_blocked", None)
            for item in devices:
                if not item.get("is_output"):
                    continue
                idx = int(item.get("index"))
                if idx in self._bad_output_device_indexes:
                    continue
                name = str(item.get("name", "")).lower()
                is_virtual = bool(resolver(item, "output")) if callable(resolver) else ("cable" in name or "vb-audio" in name)
                is_blocked = bool(blocked(item)) if callable(blocked) else False
                if is_virtual and not is_blocked:
                    candidates.append(idx)
        except Exception as exc:
            self.log.warning("Falha ao listar cabos virtuais: %s", exc)
        return candidates

    def _resolve_output_device_index(self) -> int | None:
        configured = self._config_output_device_index()
        virtual_candidates = self._virtual_output_candidates()
        if configured is not None:
            if not self._virtual_only_audio() or configured in virtual_candidates:
                return configured
            self.log.warning("Ignorando device_index=%s: não é cabo virtual.", configured)
        if self.audio_devices:
            try:
                resolved = self.audio_devices.resolve_output_device()
                if resolved is not None:
                    resolved = int(resolved)
                    if resolved not in self._bad_output_device_indexes:
                        if not self._virtual_only_audio() or resolved in virtual_candidates:
                            return resolved
            except Exception as exc:
                self.log.warning("Falha ao resolver output device: %s", exc)
        return None

    def _device_name_from_index(self, idx: int | None) -> str | None:
        if idx is None:
            return None
        pa = None
        try:
            pa = pyaudio.PyAudio()
            info = pa.get_device_info_by_index(int(idx))
            if info.get("maxOutputChannels", 0) <= 0:
                return None
            return str(info.get("name", "") or "").strip() or None
        except Exception:
            return None
        finally:
            try:
                if pa is not None:
                    pa.terminate()
            except Exception:
                pass

    def _init_pygame_mixer(self) -> None:
        """Inicializa pygame apenas como fallback, sempre tentando prender no cabo virtual.

        O caminho principal de playback agora é sounddevice, porque ele aceita device_index
        de forma determinística. O pygame fica como plano B para formatos que o
        soundfile não decodificar, mas nunca deve cair na saída padrão em modo
        virtual-only.
        """
        idx = self._resolve_output_device_index()
        device_name = self._device_name_from_index(idx)
        self._pygame_device_name = device_name
        try:
            if pygame.mixer.get_init():
                pygame.mixer.quit()
        except Exception:
            pass
        try:
            kwargs = {"frequency": 44100, "size": -16, "channels": 2, "buffer": 1024}
            if device_name:
                kwargs["devicename"] = device_name
            elif self._virtual_only_audio():
                self._pygame_ready = False
                return
            pygame.mixer.init(**kwargs)
            self._pygame_ready = True
        except Exception as exc:
            self._pygame_ready = False
            if not self._pygame_warning_printed:
                print(f"[TTS2] AVISO: pygame indisponível para o cabo virtual ({exc}); usando sounddevice.")
                self._pygame_warning_printed = True

    async def _play_file(self, path: Path) -> None:
        current_mode = str(getattr(self.state, "input_mode", "pc"))
        discord_vc = getattr(self.state, "discord_voice_client", None)
        if current_mode == "discord" and discord_vc is not None:
            await self._play_to_discord_vc(discord_vc, path)
            return

        # Caminho principal: sounddevice com device_index do cabo virtual.
        # Isso evita o mixer cair na saída padrão do Windows e reduz cortes no final.
        if await self._play_file_sounddevice(path):
            return
        # Fallback: pygame preso ao mesmo cabo virtual, útil se o arquivo vier em MP3.
        await self._play_file_pygame(path)

    async def _play_file_pygame(self, path: Path) -> bool:
        if not self._pygame_ready:
            self._init_pygame_mixer()
        if not self._pygame_ready:
            return False
        if self._virtual_only_audio() and not self._pygame_device_name:
            return False
        try:
            await asyncio.to_thread(pygame.mixer.music.load, str(path))
            await asyncio.to_thread(pygame.mixer.music.play)
        except Exception as exc:
            if not self._pygame_warning_printed:
                print(f"[TTS2] AVISO: pygame play falhou no cabo virtual: {exc}")
                self._pygame_warning_printed = True
            return False
        while not self._interrupted():
            try:
                busy = pygame.mixer.music.get_busy()
            except Exception:
                busy = False
            if not busy:
                break
            await asyncio.sleep(0.03)
        if self._interrupted():
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        try:
            if hasattr(pygame.mixer.music, "unload"):
                pygame.mixer.music.unload()
        except Exception:
            pass
        tail = max(0.0, self.playback_tail_padding_ms / 1000.0)
        if tail and not self._interrupted():
            await asyncio.sleep(tail)
        if not self._device_success_printed:
            print(f"[TTS2] áudio confirmado no cabo virtual: {self._pygame_device_name}")
            self._device_success_printed = True
        return True

    async def _play_file_sounddevice(self, path: Path) -> bool:
        if sd is None:
            if not self._device_error_printed:
                print("[TTS2] ERRO: sounddevice indisponível; não consigo garantir cabo virtual por device_index.")
                self._device_error_printed = True
            return False
        try:
            import soundfile as sf
            data, samplerate = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception:
            # Normal quando o provedor retornar MP3 e o libsndfile local não suportar MP3.
            return False

        idx = self._resolve_output_device_index()
        candidates = [idx] if idx is not None else []
        if self._virtual_only_audio():
            candidates.extend([x for x in self._virtual_output_candidates() if x not in candidates])
        elif idx is None:
            candidates.append(None)  # type: ignore[arg-type]

        for device_index in candidates:
            try:
                await asyncio.to_thread(sd.play, data, samplerate, device=device_index, blocking=False)
                await asyncio.to_thread(sd.wait)
                tail = max(0.0, self.playback_tail_padding_ms / 1000.0)
                if tail and not self._interrupted():
                    await asyncio.sleep(tail)
                if not self._device_success_printed:
                    name = self._device_name_from_index(device_index) if device_index is not None else "saída padrão"
                    print(f"[TTS2] áudio confirmado no cabo virtual: {name or device_index}")
                    self._device_success_printed = True
                return True
            except Exception as exc:
                self.log.warning("sounddevice falhou no device_index=%s: %s", device_index, exc)
                if device_index is not None:
                    self._bad_output_device_indexes.add(int(device_index))
        if not self._device_error_printed:
            print("[TTS2] ERRO: nenhum cabo virtual disponível. Não usei SteelSeries nem Windows padrão.")
            self._device_error_printed = True
        return False

    async def _play_to_discord_vc(self, vc, path: Path) -> None:
        try:
            import discord  # type: ignore
        except ImportError:
            self.log.warning("[TTS2 Discord] py-cord não instalado.")
            return
        try:
            if getattr(vc, "is_playing", lambda: False)():
                vc.stop()
            source = discord.FFmpegPCMAudio(str(path))
            volume = float(self.config.get("tts.discord_voice_volume", 1.0))
            source = discord.PCMVolumeTransformer(source, volume=volume)
        except Exception as exc:
            self.log.warning("[TTS2 Discord] Falha ao preparar áudio: %s", exc)
            return
        done = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _after(error):
            loop.call_soon_threadsafe(done.set)

        try:
            vc.play(source, after=_after)
        except Exception as exc:
            self.log.warning("[TTS2 Discord] vc.play falhou: %s", exc)
            return
        while not done.is_set() and not self._interrupted():
            await asyncio.sleep(0.05)
        if self._interrupted():
            try:
                vc.stop()
            except Exception:
                pass

    def _safe_delete_file(self, path: Path | None) -> None:
        if not path:
            return
        for _ in range(8):
            try:
                if path.exists():
                    path.unlink()
                return
            except PermissionError:
                time.sleep(0.08)
            except Exception:
                return

    def get_status(self) -> dict[str, object]:
        api_key_env = self.cartesia_api_key_env if self.engine == "cartesia" else self.eleven_api_key_env
        voice_id_env = self.cartesia_voice_id_env if self.engine == "cartesia" else self.eleven_voice_id_env
        return {
            "provider": "tts2",
            "engine": self.engine,
            "cartesia_model": self.cartesia_model_id,
            "elevenlabs_model": self.eleven_model_id,
            "cartesia_key_env": self.cartesia_api_key_env,
            "cartesia_voice_id_env": self.cartesia_voice_id_env,
            "elevenlabs_key_env": self.eleven_api_key_env,
            "elevenlabs_voice_id_env": self.eleven_voice_id_env,
            "api_key_env": api_key_env,
            "voice_id_env": voice_id_env,
            "api_key_configured": bool(self.cartesia_api_key if self.engine == "cartesia" else self.eleven_api_key),
            "voice_id_configured": bool(self.cartesia_voice_id if self.engine == "cartesia" else self.eleven_voice_id),
            "emotion_mode": self.emotion_mode,
            "last_tts_emotion": getattr(self.state, "last_tts_emotion", "neutral"),
        }
