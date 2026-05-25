from __future__ import annotations

from services.tts2 import TTS2Service


class CartesiaTTSService(TTS2Service):
    """TTS principal via Cartesia, separado do ElevenLabs e do Pocket local."""

    def __init__(self, config, state, event_bus, audio_devices=None, vtube_studio=None) -> None:
        try:
            config.set("tts.tts2.engine", "cartesia")
        except Exception:
            pass
        super().__init__(config, state, event_bus, audio_devices=audio_devices, vtube_studio=vtube_studio)
        self.engine = "cartesia"
        self.provider = "cartesia"
