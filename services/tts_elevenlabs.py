from __future__ import annotations

from services.tts2 import TTS2Service


class ElevenLabsTTSService(TTS2Service):
    """TTS via ElevenLabs, separado do Cartesia e do Pocket local."""

    def __init__(self, config, state, event_bus, audio_devices=None, vtube_studio=None) -> None:
        try:
            config.set("tts.tts2.engine", "elevenlabs")
        except Exception:
            pass
        super().__init__(config, state, event_bus, audio_devices=audio_devices, vtube_studio=vtube_studio)
        self.engine = "elevenlabs"
        self.provider = "elevenlabs"
