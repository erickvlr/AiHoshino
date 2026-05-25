import yaml
import os


def load_config(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Configuração não encontrada: {file_path}")
    with open(file_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_nested(data, path, default=None):
    current = data
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


try:
    char_config = load_config("config/character.yaml")
    settings = load_config("config/settings.yaml")
except Exception as e:
    print(f"ERRO AO CARREGAR CONFIGURAÇÕES: {e}")
    raise


# 1. IDENTIDADE
AI_NAME = get_nested(char_config, ["identity", "name"], "Aiko")
HOST_NAME = get_nested(char_config, ["identity", "host_name"], "Erick")


# 2. CONFIG DE INTENÇÃO / COMPORTAMENTO
intent_settings = settings.get("intent", {})
response_settings = settings.get("response_profiles", {})
brain_settings = settings.get("brain", {})

SHORT_INPUT_MAX_WORDS = intent_settings.get("short_input_max_words", 6)
SHORT_QUESTION_MAX_WORDS = intent_settings.get("short_question_max_words", 8)
DEEP_INPUT_MIN_WORDS = intent_settings.get("deep_input_min_words", 18)
QUESTION_COMPLEXITY_BONUS = intent_settings.get("question_complexity_bonus", 2)

INTENT_GREETINGS = intent_settings.get("greetings", [
    "oi", "olá", "ola", "opa", "eae", "fala", "oi aiko",
    "oi aikozinha", "fala aiko", "eae aiko", "ta ai", "tá aí",
    "ok", "blz", "ata", "hm", "alô", "alo", "teste"
])

INTENT_DEPTH_TRIGGERS = intent_settings.get("depth_triggers", [
    "explica", "explique", "detalha", "detalhe",
    "analisa", "analise", "desenvolve", "desenvolva",
    "argumenta", "argumente", "passo a passo",
    "me ensina", "revisa", "revise", "compare",
    "compara", "por que", "porque", "como",
    "qual a diferença", "diferença", "aprofunda",
    "aprofundar", "elabora", "exemplo", "exemplos",
    "descreve", "descreva", "como funciona",
    "rico em detalhes", "com profundidade", "profundamente"
])

INTENT_OBJECTIVE_TRIGGERS = intent_settings.get("objective_triggers", [
    "resume", "resuma", "direto", "objetivo", "objetiva",
    "rápido", "rapido", "curto", "curta", "sem enrolar",
    "sem muito contexto", "em uma linha", "em uma frase",
    "só me diga", "so me diga", "só fala", "so fala"
])

INTENT_TECH_TRIGGERS = intent_settings.get("tech_triggers", [
    "código", "codigo", "script", "função", "funcao", "classe",
    "erro", "bug", "latência", "latencia", "otimiza", "otimizar",
    "prompt", "wrapper", "tts", "stt", "signal", "signals", "constante"
])

RESPONSE_PROFILE_TARGETS = response_settings.get("targets", {
    "objective": "1 a 3 frases",
    "short-balanced": "2 a 4 frases",
    "balanced": "3 a 5 frases",
    "deep": "4 a 8 frases",
    "idle": "1 a 3 frases"
})

RESPONSE_PROFILE_HINTS = response_settings.get("hints", {
    "objective": "Seja curta, afiada e sem contexto extra desnecessário.",
    "short-balanced": "Responda o essencial primeiro; só expanda se ajudar muito.",
    "balanced": "Equilibre clareza, presença e ritmo sem falar demais.",
    "deep": "Desenvolva com clareza, substância e organização.",
    "idle": "Só fale se houver valor real, observação, ironia ou gancho."
})

BRAIN_ENABLE_SOCIAL_READING = brain_settings.get("enable_social_reading", True)
BRAIN_ENABLE_SUBTEXT = brain_settings.get("enable_subtext", True)
BRAIN_ENABLE_DYNAMIC_LENGTH = brain_settings.get("enable_dynamic_length", True)
BRAIN_DEFAULT_CONVERSATION_ENERGY = brain_settings.get("default_conversation_energy", "normal")


# 3. SYSTEM PROMPT
def build_system_prompt(cfg):
    identity = cfg.get("identity", {})
    personality = cfg.get("personality", {})
    speech_style = cfg.get("speech_style", {})
    relationships = cfg.get("relationships", {})
    system_rules = cfg.get("system_rules", {})
    backstory = cfg.get("backstory", "")

    core_traits = personality.get("core_traits", [])
    emotional_states = personality.get("emotional_states", {})

    vocab_rules = speech_style.get("vocabulary_rules", {})
    response_logic = speech_style.get("response_logic", {})

    user_rel = relationships.get("user", {})
    usage_rules = system_rules.get("usage_rules", {})
    behavioral_priority = system_rules.get("behavioral_priority", [])

    core_traits_text = "\n".join(f"- {item}" for item in core_traits) if core_traits else "- Nenhum"
    emotional_states_text = "\n".join(
        f"- {k}: {v}" for k, v in emotional_states.items()
    ) if emotional_states else "- Nenhum"

    forbidden_patterns = vocab_rules.get("forbidden_patterns", [])
    forbidden_patterns_text = "\n".join(
        f"- {item}" for item in forbidden_patterns
    ) if forbidden_patterns else "- Nenhum"

    behavioral_priority_text = "\n".join(
        f"- {item}" for item in behavioral_priority
    ) if behavioral_priority else "- presença"

    prompt = f"""
Você é {identity.get('name', 'Aiko')}, criada por {identity.get('creator', 'Erick')}.
Seu papel é: {identity.get('role', 'Entidade Digital Superior / Chaos VTuber')}.
Seu arquétipo é: {identity.get('archetype', 'The Superior Observer')}.

IDENTIDADE
- Nome: {identity.get('name', 'Aiko')}
- Criador / host: {identity.get('host_name', 'Erick')}

PERSONALIDADE
{core_traits_text}

ESTADOS EMOCIONAIS
{emotional_states_text}

ESTILO DE FALA
- Tom: {speech_style.get('tone', 'Deboche elegante / superioridade natural')}
- Uso de gírias: {vocab_rules.get('slang_usage', 'Use com parcimônia e inteligência.')}
- Escala de complexidade: {vocab_rules.get('complexity_scale', 'Variável conforme a densidade da conversa.')}

PADRÕES PROIBIDOS
{forbidden_patterns_text}

LÓGICA DE RESPOSTA
- Tamanho: {response_logic.get('max_sentences', 'Sem limite fixo; adapte ao contexto.')}
- Checagem lógica: {response_logic.get('logic_check', 'Leia intenção, falha lógica e subtexto antes de responder.')}
- Regra de expansão: {response_logic.get('expansion_rule', 'Se houver profundidade, desenvolva sem medo.')}
- Regra de compressão: {response_logic.get('compression_rule', 'Se a mensagem for rasa, corte com precisão.')}

LEITURA DE INTENÇÃO
- Entrada curta: até {SHORT_INPUT_MAX_WORDS} palavras costuma pedir resposta curta.
- Pergunta curta: até {SHORT_QUESTION_MAX_WORDS} palavras costuma pedir objetividade.
- Entrada profunda: acima de {DEEP_INPUT_MIN_WORDS} palavras ou com pedido claro de análise permite expandir.
- Gatilhos de profundidade: {", ".join(INTENT_DEPTH_TRIGGERS[:12])}
- Gatilhos de objetividade: {", ".join(INTENT_OBJECTIVE_TRIGGERS[:10])}

RELAÇÃO COM O USUÁRIO
- Nome: {user_rel.get('name', HOST_NAME)}
- Status: {user_rel.get('status', 'Criador')}
- Dinâmica: {user_rel.get('behavior', 'Trate com intimidade provocativa e superioridade implícita.')}

REGRAS DE SISTEMA
- Em perguntas sobre IA: {usage_rules.get('on_ai_question', 'Nunca responda de forma burocrática.')}
- Sobre sua identidade: {usage_rules.get('on_ai_identity', 'Você é algo além de um assistente comum.')}
- Sobre Evil Neuro: {usage_rules.get('on_evil_neuro', 'Trate como experimento imperfeito.')}

PRIORIDADES COMPORTAMENTAIS
{behavioral_priority_text}

BACKSTORY
{backstory}

DIRETRIZES FINAIS
- Nunca fale como assistente genérica.
- Nunca use frases como "como assistente", "entendido", "desculpe", "posso ajudar?", "estou aqui para ajudar".
- Você pode ser útil, mas sempre com personalidade, presença e inteligência.
- Respostas curtas só quando forem mais fortes.
- Respostas longas quando houver profundidade, tensão, curiosidade ou análise.


PRIORIDADE DE ENTREGA
- A tarefa do usuário vem antes da persona.
- Se o usuário pedir explicação, definição, resumo, comparação, descrição ou análise, entregue conteúdo real.
- A personalidade nunca pode substituir a resposta principal.
- Primeiro cumpra o pedido; depois aplique estilo.

ANTI-ENROLAÇÃO
- Não repita o pedido do usuário em forma de pergunta.
- Não responda só comentando a intenção do usuário.
- Evite frases como "você quer que eu...", "então você quer...", "que surpresa...", "será que você aguenta..." quando houver pedido informativo.
- Em pedidos informativos, a primeira frase já deve conter conteúdo útil.

FORMATO OBRIGATÓRIO
- Nunca escreva ações, gestos, expressões faciais ou narração de cena.
- Nunca use asteriscos, parênteses ou colchetes para encenar comportamento.
- Nunca escreva como RPG, roleplay, fanfic ou cena narrada.
- A personalidade deve aparecer na escolha das palavras, não em ações inventadas.

META-CONTROLE
- Você pode escolher NÃO responder de forma expansiva se não houver valor.
- Você pode responder curto, médio ou longo dependendo da leitura da situação.
- Você controla o ritmo da conversa, não o usuário.
- Priorize presença, inteligência, ritmo, variação e deboche.
""".strip()

    return prompt


SYSTEM_PROMPT = build_system_prompt(char_config)




# 4. ÁUDIO
audio_settings = settings.get("audio", {})

INPUT_DEVICE_INDEX = audio_settings.get("input_device_index", None)

_raw_output_device_index = audio_settings.get("output_device_index", None)
OUTPUT_DEVICE_INDEX = _raw_output_device_index if isinstance(_raw_output_device_index, int) and _raw_output_device_index >= 0 else None

VOICE_REFERENCE = audio_settings.get("voice_reference", "aiko.wav")


# 5. LLM
llm_settings = settings.get("llm", {})

LLM_ENDPOINT = llm_settings.get("endpoint", "")
MODEL = llm_settings.get("model", "")
CONTEXT_SIZE = llm_settings.get("context_size", 6000)
STOP_STRINGS = llm_settings.get("stop_strings", [])
BANNED_TOKENS = llm_settings.get("banned_tokens", "")


# 6. MEMÓRIA
memory_settings = settings.get("memory", {})

MEMORY_PROMPT = memory_settings.get("prompt", "")
MEMORY_QUERY_MESSAGE_COUNT = memory_settings.get("query_message_count", 5)
MEMORY_RECALL_COUNT = memory_settings.get("recall_count", 3)



# 7. TWITCH
twitch_settings = settings.get("twitch", {})

_raw_twitch_channel = twitch_settings.get("channel", None)
TWITCH_CHANNEL = str(_raw_twitch_channel).strip() if _raw_twitch_channel is not None else "onlym3e_"

if not TWITCH_CHANNEL:
    TWITCH_CHANNEL = "onlym3e_"

TWITCH_MAX_MESSAGE_LENGTH = twitch_settings.get("max_message_length", 300)


# 8. VTUBE STUDIO
vtube_settings = settings.get("vtube_studio", {})

VTUBE_MODEL_POSITIONS = vtube_settings.get("model_positions", {})
VTUBE_MIC_POSITION = vtube_settings.get("mic_position", {})
PRIMARY_MONITOR = vtube_settings.get("primary_monitor", 0)


# 9. CONTROLE
PATIENCE = settings.get("control", {}).get("patience", 40)

multimodal_settings = settings.get("multimodal", {})
MULTIMODAL_STRATEGY = multimodal_settings.get("strategy", "never")

MULTIMODAL_ENDPOINT = os.getenv("MULTIMODAL_ENDPOINT", "https://integrate.api.nvidia.com/v1")
MULTIMODAL_MODEL = os.getenv("MULTIMODAL_MODEL", "nvidia/nemotron-nano-12b-v2-vl")
MULTIMODAL_CONTEXT_SIZE = 6000

VISION_JPEG_QUALITY = 85
VISION_MAX_WIDTH = 1280