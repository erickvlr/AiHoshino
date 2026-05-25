from __future__ import annotations

from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent
CONFIG_DIR: Path = ROOT_DIR / "config"
DATA_DIR: Path = ROOT_DIR / "data"
MEMORY_DIR: Path = DATA_DIR / "memory"
CHROMA_DIR: Path = MEMORY_DIR / "chroma_db"
CACHE_DIR: Path = DATA_DIR / "cache"
LOG_DIR: Path = DATA_DIR / "logs"
PLUGIN_DIR: Path = ROOT_DIR / "plugins"

DEFAULT_CONFIG_PATH: Path = CONFIG_DIR / "config.yaml"
DEFAULT_CHARACTER_PATH: Path = CONFIG_DIR / "character.yaml"
ENV_PATH: Path = ROOT_DIR / ".env"

# Nomes centrais do host e da IA.
# Mantenha nomes de manutenção aqui para evitar hardcode espalhado no projeto.
HOST_AI_NAME: str = "Ai Hoshino"
HOST_NAME: str = "Erick"

AI_NAME: str = HOST_AI_NAME
AI_HOST_NAME: str = HOST_AI_NAME
AI_HOSTNAME: str = HOST_AI_NAME
AI_HOST_DISPLAY: str = HOST_AI_NAME
HOSTNAME: str = HOST_NAME
HOST_DISPLAY: str = HOST_NAME

def host_name() -> str:
    return HOST_NAME

def host_ai_name() -> str:
    return HOST_AI_NAME

DEFAULT_USER_ID: str = HOSTNAME
DEFAULT_SESSION_ID: str = "local-session"

EVENT_STT_PARTIAL: str = "stt.partial"
EVENT_STT_FINAL: str = "stt.final"
EVENT_STT_LISTENING_STARTED: str = "stt.listening.started"
EVENT_STT_LISTENING_STOPPED: str = "stt.listening.stopped"

EVENT_AUDIO_DEVICES_REFRESHED: str = "audio.devices.refreshed"
EVENT_COMMAND_HANDLED: str = "command.handled"
EVENT_ORCH_RECEIVED: str = "orchestrator.received"
EVENT_ORCH_CONTEXT_READY: str = "orchestrator.context_ready"
EVENT_LLM_TEXT_START: str = "llm.text.start"
EVENT_LLM_TEXT_DONE: str = "llm.text.done"
EVENT_LLM_IMAGE_DONE: str = "llm.image.done"
EVENT_TTS_START: str = "tts.start"
EVENT_TTS_DONE: str = "tts.done"
EVENT_MEMORY_WRITTEN: str = "memory.written"
EVENT_PLUGIN_CALLED: str = "plugin.called"
EVENT_CONTROLLER_ACTION: str = "controller.action"
EVENT_VTS_CONNECTED: str = "vtube.connected"
EVENT_VTS_DISCONNECTED: str = "vtube.disconnected"
EVENT_ERROR: str = "system.error"

# -----------------------------------------------------------------------------
# TTS LOCAL - GPT-SoVITS
# -----------------------------------------------------------------------------
# Coloque seu áudio de referência aqui:
#   projetoVtuberIA/voice/audio.wav
# Assim você não precisa escrever caminho C:/Users/... no config.yaml.
VOICE_DIR: Path = ROOT_DIR / "voice"
GPTSOVITS_REF_AUDIO_PATH: Path = VOICE_DIR / "aiko.wav"
GPTSOVITS_API_URL: str = "http://127.0.0.1:9880/tts"

# Edite este texto para ser EXATAMENTE o que é falado em voice/audio.wav.
# Exemplo: "oi, eu sou a sua assistente virtual"
GPTSOVITS_PROMPT_TEXT: str = "ficar ao seu lado mostrando a você quem eu sou você sabe que eu faria"
GPTSOVITS_PROMPT_LANG: str = "auto"
GPTSOVITS_TEXT_LANG: str = "auto"
