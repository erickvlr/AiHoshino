from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from constants import AI_HOSTNAME, AI_NAME, DEFAULT_SESSION_ID, DEFAULT_USER_ID, HOSTNAME, HOST_NAME


@dataclass
class TurnContext:
    user_text: str
    source: str = "console"
    user_id: str = DEFAULT_USER_ID
    session_id: str = DEFAULT_SESSION_ID
    wants_voice: bool = True
    wants_image_analysis: bool = False
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AppState:
    running: bool = True
    ai_speaking: bool = False
    ai_speaking_started_at: float = 0.0
    ai_speaking_ended_at: float = 0.0
    interrupt_requested: bool = False
    ai_thinking: bool = False
    stt_listening: bool = False
    stt_paused: bool = False
    vtube_connected: bool = False
    last_user_text: str = ""
    last_answer_text: str = ""
    last_response: str = ""
    active_scene: Optional[str] = None
    mood: str = "neutral"
    emotion_profile: Dict[str, Any] = field(default_factory=dict)
    prompt_tags: List[str] = field(default_factory=list)
    plugin_shared: Dict[str, Any] = field(default_factory=dict)
    audio_devices: Dict[str, Any] = field(default_factory=dict)
    paths: Dict[str, Path] = field(default_factory=dict)
    ai_name: str = AI_NAME
    ai_hostname: str = AI_HOSTNAME
    host_name: str = HOST_NAME
    host_hostname: str = HOSTNAME
    last_visual_context: str = ""
    last_visual_source: str = ""
    last_visual_at: float = 0.0
    visual_mode_active: bool = False
    controller_enabled: bool = True
    autonomy_mode: str = "balanced"
    memory_mode: str = "expanded"
    twitch_mode: str = "off"
    recent_turns: List[Dict[str, Any]] = field(default_factory=list)
    recent_facts: List[Dict[str, Any]] = field(default_factory=list)
    response_memory: List[Dict[str, Any]] = field(default_factory=list)
    last_controller_context: Dict[str, Any] = field(default_factory=dict)
    cognition_state: Dict[str, Any] = field(default_factory=lambda: {
        "mode": "consciousness_level",
        "attention": "user",
        "curiosity": 0.72,
        "emotional_tone": "loyal_neutral",
        "last_inner_decision": "",
    })
    emotional_memory_live: List[Dict[str, Any]] = field(default_factory=list)
    social_bonds: Dict[str, Any] = field(default_factory=dict)
    # Quando False, a IA não responde por iniciativa própria: só responde se for chamada pelo nome/menção.
    ai_server_active: bool = True
    visual_scan_enabled: bool = False
    realtime_vision_enabled: bool = False
    realtime_vision_interval_seconds: float = 5.0
    realtime_vision_last_summary: str = ""
    visual_scan_count: int = 0
    visual_comment_last_at: float = 0.0
    working_thoughts: List[Dict[str, Any]] = field(default_factory=list)
    last_user_activity_at: float = 0.0
    last_ai_activity_at: float = 0.0
    patience_enabled: bool = True
    patience_level: float = 0.0
    patience_last_prompt_at: float = 0.0
    patience_last_console_at: float = 0.0
    patience_last_activity_anchor: float = 0.0
    patience_last_stage: str = ""
    patience_interjections_in_window: int = 0
    social_energy: float = 0.45
    social_engagement: float = 0.45
    curiosity_level: float = 0.52
    emotional_decay_last_at: float = 0.0
    idle_thought_last_at: float = 0.0
    curiosity_last_topic: str = ""
    alive_loop_last_at: float = 0.0
    stt_user_speaking: bool = False  # True enquanto Deepgram detecta voz ativa (antes do final)
    console_input_active: bool = False  # True enquanto o prompt do console está aberto
    user_typing: bool = False
    user_input_active_until: float = 0.0
    last_proactive_speech_at: float = 0.0
    proactive_idle_anchor: float = 0.0
    proactive_count_in_idle_window: int = 0
    controller_permissions: Dict[str, bool] = field(
        default_factory=lambda: {
            "browser": True,
            "applications": True,
            "files": False,
            "system_keys": True,
            "network": True,
        }
    )
    # Modo de entrada de voz controlado por hotkey:
    #   "pc"      → microfone local ativo, Discord voz mudo
    #   "discord" → microfone local mudo, IA ouve/responde via Discord
    input_mode: str = "pc"
    # Voice client Discord ativo (definido pelo DiscordChatService ao entrar em chamada)
    discord_voice_client: Any = None
    # Autonomia real / Safety Governor
    autonomy_enabled: bool = True
    autonomy_action_timestamps: List[float] = field(default_factory=list)
    autonomy_last_external_message_at: float = 0.0
    pending_approvals: Dict[str, Any] = field(default_factory=dict)
    recent_discord_messages: List[Dict[str, Any]] = field(default_factory=list)
