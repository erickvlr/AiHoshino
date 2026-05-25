from __future__ import annotations

from pathlib import Path

from constants import CACHE_DIR, CHROMA_DIR, DATA_DIR, LOG_DIR, MEMORY_DIR, PLUGIN_DIR, ROOT_DIR
from app.application import VtuberApplication
from app.config_loader import ConfigLoader
from app.event_bus import EventBus
from app.state import AppState
from llms.llmimagem import LLMImagem
from llms.llmtext import LLMText
from modules.custom_prompt import CustomPromptModule
from modules.injection import InjectionRegistry
from modules.memory import MemoryModule
from modules.mcp_manager import MCPManager
from modules.orchestrator import OrchestratorModule
from modules.plugin_manager import PluginManager
from services.audio_devices import AudioDeviceService
from services.controller import ControllerService
from services.emotion_persistence import EmotionPersistence
from services.stt import STTService
from services.tts import TTSService
from services.tts2 import TTS2Service
from services.twitch_chat import TwitchChatService
from services.discord_chat import DiscordChatService
from services.security_monitor import SecurityMonitorService
from services.vtube_studio import VTubeStudioService
from services.web_research import WebResearchService
from services.autonomy_engine import AutonomyEngine
from plugins.admin_control_plugin import AdminControlPlugin
from services import vtube as vtube_bridge  # Bridge Z-Waif <=> VTubeStudioService


async def build_application() -> VtuberApplication:
    for path in [DATA_DIR, MEMORY_DIR, CHROMA_DIR, CACHE_DIR, LOG_DIR, PLUGIN_DIR]:
        Path(path).mkdir(parents=True, exist_ok=True)

    config = ConfigLoader()
    state = AppState(
        paths={
            'root': ROOT_DIR,
            'data': DATA_DIR,
            'memory': MEMORY_DIR,
            'chroma': CHROMA_DIR,
            'cache': CACHE_DIR,
            'plugins': PLUGIN_DIR,
        }
    )
    event_bus = EventBus()

    # Persistência emocional: carrega ANTES dos plugins
    emotion_persistence = EmotionPersistence(config, state)
    emotion_persistence.load()

    injections = InjectionRegistry(max_items=int(config.get('prompt.max_injections', 18)))
    custom_prompt = CustomPromptModule(config, state, injections)
    memory = MemoryModule(config, state, event_bus)
    audio_devices = AudioDeviceService(config, state, event_bus)
    vtube_studio = VTubeStudioService(config, state, event_bus)
    controller = ControllerService(config, state, event_bus)
    web_research = WebResearchService(config, state, event_bus)
    stt = STTService(config, state, event_bus, audio_devices=audio_devices)
    # TTS2 fica em arquivo separado (services/tts2.py) e só é usado quando o provider pedir ElevenLabs.
    tts_provider = str(config.get('tts.provider', 'pocket_tts')).lower().strip()
    if tts_provider in {'tts2', 'elevenlabs', 'elevenlabs2', 'eleven_labs'}:
        tts = TTS2Service(config, state, event_bus, audio_devices=audio_devices, vtube_studio=vtube_studio)
    else:
        tts = TTSService(config, state, event_bus, audio_devices=audio_devices, vtube_studio=vtube_studio)
    twitch_chat = TwitchChatService(config, state, event_bus)
    discord_chat = DiscordChatService(config, state, event_bus)
    security_monitor = SecurityMonitorService(config, state, event_bus)
    autonomy_engine = AutonomyEngine(config, state, event_bus, services={})

    services = {
        'config': config,
        'state': state,
        'event_bus': event_bus,
        'audio_devices': audio_devices,
        'vtube_studio': vtube_studio,
        'controller': controller,
        'web_research': web_research,
        'stt': stt,
        'tts': tts,
        'memory': memory,
        'custom_prompt': custom_prompt,
        'injections': injections,
        'twitch_chat': twitch_chat,
        'discord_chat': discord_chat,
        'security_monitor': security_monitor,
        'emotion_persistence': emotion_persistence,
        'autonomy_engine': autonomy_engine,
    }

    mcp_manager = MCPManager(config, state, event_bus, services=services)
    services['mcp_manager'] = mcp_manager

    plugin_manager = PluginManager(config, state, injections, event_bus, services=services)
    llm_text = LLMText(config, state, custom_prompt, injections, plugin_manager, memory, event_bus)
    llm_image = LLMImagem(config, state, custom_prompt, injections, plugin_manager, memory, event_bus)
    services['llm_text'] = llm_text
    services['llm_image'] = llm_image

    orchestrator = OrchestratorModule(
        config=config,
        state=state,
        event_bus=event_bus,
        stt=stt,
        tts=tts,
        llm_text=llm_text,
        llm_image=llm_image,
        memory=memory,
        plugin_manager=plugin_manager,
        custom_prompt=custom_prompt,
        injections=injections,
        vtube_studio=vtube_studio,
        controller=controller,
        mcp_manager=mcp_manager,
        web_research=web_research,
    )
    stt.attach_orchestrator(orchestrator)
    stt.attach_tts(tts)
    twitch_chat.attach_orchestrator(orchestrator)
    discord_chat.attach_orchestrator(orchestrator)
    discord_chat.attach_tts(tts)
    discord_chat.attach_security_monitor(security_monitor)
    if hasattr(discord_chat, 'attach_autonomy_engine'):
        discord_chat.attach_autonomy_engine(autonomy_engine)

    # ── AdminControlPlugin ────────────────────────────────────────────────────
    from plugins.base import PluginContext
    _admin_context = PluginContext(config=config, state=state, injections=injections, services=services)
    admin_plugin = AdminControlPlugin(_admin_context)
    admin_plugin.attach_discord(discord_chat)
    admin_plugin.attach_vtube(vtube_studio)
    discord_chat.attach_admin_plugin(admin_plugin)
    services['admin_plugin'] = admin_plugin

    app = VtuberApplication(
        config=config,
        state=state,
        event_bus=event_bus,
        audio_devices=audio_devices,
        vtube_studio=vtube_studio,
        controller=controller,
        stt=stt,
        tts=tts,
        llm_text=llm_text,
        llm_image=llm_image,
        memory=memory,
        plugin_manager=plugin_manager,
        custom_prompt=custom_prompt,
        injections=injections,
        orchestrator=orchestrator,
        mcp_manager=mcp_manager,
        web_research=web_research,
        twitch_chat=twitch_chat,
        discord_chat=discord_chat,
        security_monitor=security_monitor,
        emotion_persistence=emotion_persistence,
        autonomy_engine=autonomy_engine,
    )
    services['application'] = app

    # ── Bridge vtube.py (Z-Waif) ↔ VTubeStudioService ────────────────────────
    import asyncio as _asyncio
    try:
        _loop = _asyncio.get_running_loop()
    except Exception:
        _loop = None
    vtube_bridge.inject_service(vtube_studio, loop=_loop)
    vtube_bridge.start_emote_runner()

    # Injetar app no admin_plugin (app só existe aqui)
    admin_plugin.attach_app(app)
    autonomy_engine.services = services
    mcp_manager.services = services
    return app
