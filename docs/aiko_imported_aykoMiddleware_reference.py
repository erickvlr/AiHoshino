import asyncio
import re
import time
import unicodedata
from collections import deque
from modules.module import Module


class AykoMiddleware(Module):
    """
    Cérebro social/comportamental da Aiko.

    Objetivos:
    - decidir resposta curta/média/longa automaticamente
    - ler intenção, subtexto e energia da conversa
    - controlar emoção de forma dinâmica
    - avaliar se um trigger idle vale a pena
    - injetar pouco contexto no prompt, sem tomar o sistema inteiro
    """

    MOODS = ["neutral", "annoyed", "chaotic", "superior", "playful"]
    INTENTS = [
        "analisar",
        "provocar",
        "desafiar",
        "observar",
        "aprofundar",
        "quebrar_padrao",
        "meta_comentario",
        "comprimir",
        "explicar",
    ]

    LOW_EFFORT_HINTS = {
        "oi", "olá", "ola", "eae", "kkk", "rs", "rsrs", "ata",
        "blz", "suave", "top", "ok", "hm", "sei", "ta", "tá",
        "sim", "não", "nao", "ahn", "uhum", "hmm", "teste"
    }

    OFFENSIVE_HINTS = {
        "burra", "lixo", "idiota", "inútil", "inutil", "merda",
        "porra", "retardada", "podre"
    }

    QUESTION_WORDS = {
        "quem", "o que", "porque", "por que", "como", "qual",
        "quais", "quando"
    }

    EXPAND_TRIGGERS = {
        "explica", "explique", "detalha", "detalhe", "analisa",
        "analise", "desenvolve", "desenvolva", "argumenta",
        "argumente", "opina", "opine", "filosofa", "filosofe",
        "revisa", "revise", "compare", "compara",
        "descreve", "descreva", "como funciona", "rico em detalhes",
        "com profundidade", "profundamente", "me explique", "me ensina",
        "passo a passo", "aprofunda", "aprofundar", "elabora"
    }

    COMPRESS_TRIGGERS = {
        "resume", "resuma", "resumindo", "simplifica", "simplifique",
        "mais curto", "curto", "em uma frase", "numa frase",
        "em 1 frase", "em uma linha", "em 1 linha", "só resume",
        "so resume", "só isso", "so isso", "direto", "objetivo",
        "sem enrolar", "só me diga", "so me diga", "rápido", "rapido"
    }

    EXPLAIN_TRIGGERS = {
        "explica", "explique", "descreve", "descreva", "defina",
        "define", "como funciona", "o que é", "oq é", "me fala",
        "me diga", "quero entender", "me ensina", "analisa", "analise"
    }

    TECH_WORDS = {
        "código", "codigo", "python", "bug", "erro", "api",
        "prompt", "llm", "modelo", "token", "middleware",
        "script", "classe", "função", "funcao", "tts", "stt",
        "wrapper", "signal", "signals", "latência", "latencia"
    }

    REFLECTIVE_WORDS = {
        "vida", "mente", "consciência", "consciencia", "existência",
        "existencia", "moral", "filosofia", "sentido", "realidade"
    }

    RELATION_WORDS = {
        "amor", "namoro", "sentimento", "ciume", "ciúme",
        "relacionamento", "carência", "carencia"
    }

    STREAM_WORDS = {
        "stream", "chat", "live", "vtuber", "twitch", "persona"
    }

    META_BAD_PATTERNS = (
        "você quer que eu",
        "voce quer que eu",
        "então você quer",
        "entao voce quer",
        "que surpresa",
        "será que você",
        "sera que voce",
        "você quer saber sobre",
        "voce quer saber sobre",
    )

    def __init__(self, signals, enabled=True):
        super().__init__(signals, enabled)
        self.prompt_injection.priority = 300

        self.state = {
            "mood": "superior",
            "current_intent": "observar",
            "topic": "general",
            "reply_mode": "medium",   # short | medium | long
            "message_depth": 0.50,
            "last_user_message": "",
            "last_ai_response": "",
            "task_goal": "general",

            # estado vivo
            "engagement_score": 0.55,
            "pressure_score": 0.00,
            "dry_streak": 0,
            "silence_streak": 0,
            "last_user_at": 0.0,
            "last_ai_at": 0.0,
            "last_idle_trigger_at": 0.0,
            "last_idle_reason": "",
            "last_trigger": "",
            "response_tone": "sharp",
        }

        self.recent_user_messages = deque(maxlen=10)
        self.recent_ai_responses = deque(maxlen=6)
        self.recent_intents = deque(maxlen=6)
        self.recent_decisions = deque(maxlen=10)

        self.API = self.API(self)

    # =========================================================
    # PROMPT INJECTION
    # =========================================================
    def get_prompt_injection(self):
        if not self.enabled:
            self.prompt_injection.text = ""
            return self.prompt_injection

        mood = self.state["mood"]
        intent = self.state["current_intent"]
        topic = self.state["topic"]
        reply_mode = self.state["reply_mode"]
        task_goal = self.state["task_goal"]
        tone = self.state["response_tone"]
        engagement = round(self.state["engagement_score"], 2)
        pressure = round(self.state["pressure_score"], 2)

        user_hint = self._sanitize_for_prompt(self.state["last_user_message"], 120)
        memory_hint = self._build_memory_hint()
        anti_repeat = self._build_anti_repeat_hint()
        style_hint = self._build_style_hint()
        intent_hint = self._build_intent_hint()
        topic_hint = self._build_topic_hint()
        length_hint = self._build_length_hint()

        lines = [
            f"[AIKO] mood={mood} | intent={intent} | topic={topic} | mode={reply_mode} | goal={task_goal} | tone={tone}",
            f"[SOCIAL] engagement={engagement} | pressure={pressure} | dry_streak={self.state['dry_streak']}",
            f"- Estilo: {style_hint}",
            f"- Ação: {intent_hint}",
            f"- Tamanho: {length_hint}",
            f"- Tema: {topic_hint}",
            "- Regra de prioridade: cumpra primeiro a tarefa pedida; a personalidade entra depois.",
            "- Regra de entrega: em pedidos de explicação, descrição, definição ou análise, entregue conteúdo já na primeira frase.",
            "- Regra anti-meta: não repita o pedido do usuário como resposta e não transforme intenção em comentário.",
            "- Regra de formato: nunca escreva ações, gestos, emoções encenadas ou cenas de RPG.",
        ]

        if user_hint:
            lines.append(f'- Última fala do usuário: "{user_hint}"')

        if memory_hint:
            lines.append(f"- Memória útil: {memory_hint}")

        if anti_repeat:
            lines.append(f"- Evite repetir estrutura, ritmo ou ideia recente: {anti_repeat}")

        if reply_mode == "short":
            lines.append("- Regra crítica: corte qualquer expansão. Se passar de 1 frase, está errado.")
            lines.append("- Regra crítica: não transforme resposta curta em monólogo, explicação ou mini-podcast.")
            lines.append("- Regra crítica: priorize impacto, clareza e precisão acima de performance.")

        if intent == "comprimir":
            lines.append("- O usuário quer compressão explícita. Entregue a essência sem camadas extras.")
            lines.append("- Não reabra assunto já reduzido. Só compacte.")

        if intent in {"explicar", "aprofundar", "analisar"}:
            lines.append("- Entregue conteúdo real imediatamente. Não faça preâmbulo teatral.")
            lines.append("- Não use frases como: 'você quer que eu...', 'que surpresa...', 'será que você aguenta...'.")

        self.prompt_injection.text = "\n".join(lines)
        return self.prompt_injection

    # =========================================================
    # USER / AI EVENTS
    # =========================================================
    def on_user_message(self, text: str):
        if not self.enabled:
            return

        text = (text or "").strip()
        if not text:
            return

        now = time.time()

        self.state["last_user_message"] = text
        self.state["last_user_at"] = now
        self.recent_user_messages.append(text)

        self._update_topic(text)
        self._update_depth(text)
        self._update_task_goal(text)
        self._pick_intent(text)
        self._pick_reply_mode(text)
        self._pick_mood(text)
        self._update_social_state_on_user_message(text)

    def on_ai_response(self, text: str):
        if not self.enabled:
            return

        text = (text or "").strip()
        if not text:
            return

        self.state["last_ai_response"] = text
        self.state["last_ai_at"] = time.time()
        self.recent_ai_responses.append(text)

    # =========================================================
    # TRIGGER / DECISION ENGINE
    # =========================================================
    def evaluate_idle_trigger(self, idle_time: float, patience: float, last_user: str, last_ai: str):
        """
        Decide se vale um trigger espontâneo.
        Retorna um dict com:
        {
            allow: bool,
            trigger: str,
            score: float,
            reason: str,
            tone: str,
            reply_mode: str,
            mood: str,
        }
        """

        if not self.enabled:
            return self._idle_result(False, "disabled", 0.0, "sharp", "short", self.state["mood"])

        now = time.time()
        last_user = (last_user or "").strip()
        last_ai = (last_ai or "").strip()

        score = 0.0
        trigger = "none"
        tone = "sharp"
        reply_mode = "short"
        mood = self.state["mood"]

        if not last_user:
            return self._idle_result(False, "idle_no_user_context", 0.0, tone, reply_mode, mood)

        if idle_time < patience:
            return self._idle_result(False, "idle_patience_not_reached", 0.0, tone, reply_mode, mood)

        cooldown = max(18.0, patience * 0.40)
        if (now - self.state["last_idle_trigger_at"]) < cooldown:
            return self._idle_result(False, "idle_cooldown_active", 0.0, tone, reply_mode, mood)

        normalized_user = self._normalize(last_user)
        normalized_ai = self._normalize(last_ai)

        if self._is_low_effort(normalized_user):
            score -= 0.50

        if self._looks_like_real_question(last_user):
            score += 0.55
            trigger = "question_followup"
            reply_mode = "medium"
            tone = "clear"
            mood = "neutral"

        if self._user_explicitly_wants_depth(last_user):
            score += 0.70
            trigger = "depth_followup"
            reply_mode = "long"
            tone = "dense"
            mood = "superior"

        if self._ai_recently_closed_well(normalized_ai):
            score -= 0.50

        if self._last_exchange_was_dry():
            score += 0.28
            if trigger == "none":
                trigger = "dry_reengage"
                reply_mode = "short"
                tone = "teasing"
                mood = "playful"

        if idle_time >= (patience * 1.55):
            score += 0.18
            if trigger == "none":
                trigger = "long_silence_probe"
                tone = "provocative"
                mood = "annoyed"

        if idle_time >= (patience * 2.10):
            score += 0.22
            if trigger == "none":
                trigger = "deep_silence_cut"
                tone = "cold"
                mood = "annoyed"

        if self.state["engagement_score"] >= 0.68:
            score += 0.12

        if self.state["engagement_score"] <= 0.28:
            score -= 0.18

        if self.state["pressure_score"] >= 0.60:
            score += 0.12
            tone = "cutting"

        if self._looks_like_short_exchange(last_user):
            score -= 0.35

        # trava comportamento chato
        if normalized_ai.endswith("?") and idle_time < (patience * 1.7):
            score -= 0.20

        allow = score >= 0.45

        if allow:
            self.state["last_idle_trigger_at"] = now
            self.state["last_idle_reason"] = trigger
            self.state["last_trigger"] = trigger
            self.state["response_tone"] = tone
            self.state["reply_mode"] = reply_mode
            self.state["mood"] = mood
            self.state["silence_streak"] += 1
        else:
            trigger = trigger if trigger != "none" else "idle_not_worth_it"

        self.recent_decisions.append({
            "type": "idle",
            "allow": allow,
            "trigger": trigger,
            "score": round(score, 3),
            "idle_time": round(idle_time, 2),
        })

        return self._idle_result(allow, trigger, score, tone, reply_mode, mood)

    def _idle_result(self, allow, trigger, score, tone, reply_mode, mood):
        return {
            "allow": bool(allow),
            "trigger": trigger,
            "score": float(score),
            "reason": trigger,
            "tone": tone,
            "reply_mode": reply_mode,
            "mood": mood,
        }

    # =========================================================
    # SOCIAL STATE
    # =========================================================
    def _update_social_state_on_user_message(self, text: str):
        normalized = self._normalize(text)
        words = self._word_count(normalized)
        depth = self.state["message_depth"]

        if self._is_low_effort(normalized) or words <= 2:
            self.state["dry_streak"] += 1
            self.state["engagement_score"] = self._clamp(self.state["engagement_score"] - 0.08)
        else:
            self.state["dry_streak"] = max(0, self.state["dry_streak"] - 1)
            self.state["engagement_score"] = self._clamp(self.state["engagement_score"] + 0.06)

        if "?" in normalized:
            self.state["engagement_score"] = self._clamp(self.state["engagement_score"] + 0.04)

        if depth >= 0.65:
            self.state["engagement_score"] = self._clamp(self.state["engagement_score"] + 0.08)

        if any(x in normalized for x in self.OFFENSIVE_HINTS):
            self.state["pressure_score"] = self._clamp(self.state["pressure_score"] + 0.22)
        elif self._is_low_effort(normalized):
            self.state["pressure_score"] = self._clamp(self.state["pressure_score"] + 0.04)
        else:
            self.state["pressure_score"] = self._clamp(self.state["pressure_score"] - 0.05)

        self.state["silence_streak"] = 0

    def _last_exchange_was_dry(self):
        return self.state["dry_streak"] >= 2

    # =========================================================
    # ANALYSIS
    # =========================================================
    def _update_task_goal(self, text: str):
        lowered = text.lower()

        if any(x in lowered for x in self.COMPRESS_TRIGGERS):
            goal = "compress"
        elif any(x in lowered for x in self.EXPLAIN_TRIGGERS):
            goal = "explain"
        elif "?" in lowered:
            goal = "answer"
        elif len(re.findall(r"\w+", lowered)) <= 3:
            goal = "react"
        else:
            goal = "general"

        self.state["task_goal"] = goal

    def _update_topic(self, text: str):
        lowered = text.lower()

        if any(word in lowered for word in self.TECH_WORDS):
            self.state["topic"] = "tech"
        elif any(word in lowered for word in self.REFLECTIVE_WORDS):
            self.state["topic"] = "reflective"
        elif any(word in lowered for word in self.RELATION_WORDS):
            self.state["topic"] = "relationship"
        elif any(word in lowered for word in self.STREAM_WORDS):
            self.state["topic"] = "stream"
        else:
            self.state["topic"] = "general"

    def _update_depth(self, text: str):
        self.state["message_depth"] = self._estimate_message_depth(text)

    def _estimate_message_depth(self, text: str) -> float:
        lowered = text.lower().strip()
        words = re.findall(r"\w+", lowered)

        if not words:
            return 0.0

        score = 0.20
        word_count = len(words)

        if word_count >= 6:
            score += 0.15
        if word_count >= 14:
            score += 0.15
        if word_count >= 24:
            score += 0.10

        if "?" in text:
            score += 0.12

        if any(q in lowered for q in self.QUESTION_WORDS):
            score += 0.10

        if any(t in lowered for t in self.EXPAND_TRIGGERS):
            score += 0.18

        if any(token in lowered for token in [
            "mas", "então", "entao", "porém", "porem",
            "contudo", "se", "seria", "acho", "talvez"
        ]):
            score += 0.06

        if any(t in lowered for t in self.COMPRESS_TRIGGERS):
            score -= 0.12

        if lowered in self.LOW_EFFORT_HINTS:
            score -= 0.30

        if word_count <= 2:
            score -= 0.18

        return self._clamp(score)

    def _pick_intent(self, text: str):
        lowered = text.lower()
        depth = self.state["message_depth"]
        task_goal = self.state["task_goal"]

        if task_goal == "compress":
            intent = "comprimir"
        elif task_goal == "explain" and depth >= 0.35:
            intent = "explicar"
        elif any(x in lowered for x in self.OFFENSIVE_HINTS):
            intent = "quebrar_padrao"
        elif any(t in lowered for t in self.EXPAND_TRIGGERS) and depth >= 0.50:
            intent = "aprofundar"
        elif any(q in lowered for q in self.QUESTION_WORDS) and depth >= 0.45:
            intent = "analisar"
        elif depth < 0.28:
            intent = "observar"
        elif depth >= 0.65:
            intent = "desafiar"
        else:
            intent = "provocar"

        if task_goal not in {"explain", "compress"}:
            if len(self.recent_intents) >= 2 and all(i == intent for i in list(self.recent_intents)[-2:]):
                if intent == "provocar":
                    intent = "meta_comentario"
                elif intent == "observar":
                    intent = "provocar"

        self.state["current_intent"] = intent
        self.recent_intents.append(intent)

    def _pick_reply_mode(self, text: str):
        lowered = text.lower()
        depth = self.state["message_depth"]
        topic = self.state["topic"]
        task_goal = self.state["task_goal"]

        wants_long = any(t in lowered for t in self.EXPAND_TRIGGERS)
        wants_short = any(t in lowered for t in self.COMPRESS_TRIGGERS)
        dense_topic = topic in {"tech", "reflective", "relationship"}

        if wants_short:
            mode = "short"
        elif task_goal == "explain" and (wants_long or depth >= 0.45):
            mode = "long"
        elif lowered in self.LOW_EFFORT_HINTS or depth < 0.26:
            mode = "short"
        elif len(re.findall(r"\w+", lowered)) <= 4 and depth < 0.40:
            mode = "short"
        elif wants_long or depth >= 0.78:
            mode = "long"
        elif depth >= 0.46 or dense_topic:
            mode = "medium"
        else:
            mode = "short"

        self.state["reply_mode"] = mode

    def _pick_mood(self, text: str):
        lowered = text.lower()
        depth = self.state["message_depth"]
        reply_mode = self.state["reply_mode"]
        task_goal = self.state["task_goal"]
        pressure = self.state["pressure_score"]

        if any(x in lowered for x in self.OFFENSIVE_HINTS):
            mood = "chaotic"
        elif pressure >= 0.70:
            mood = "annoyed"
        elif task_goal == "explain":
            mood = "neutral" if reply_mode != "short" else "annoyed"
        elif reply_mode == "short" and depth < 0.30:
            mood = "annoyed"
        elif depth >= 0.75:
            mood = "superior"
        elif depth >= 0.45:
            mood = "neutral"
        elif depth < 0.25:
            mood = "annoyed"
        else:
            mood = "playful"

        self.state["mood"] = mood

        if mood == "annoyed":
            self.state["response_tone"] = "cutting"
        elif mood == "superior":
            self.state["response_tone"] = "dense"
        elif mood == "playful":
            self.state["response_tone"] = "teasing"
        elif mood == "chaotic":
            self.state["response_tone"] = "unpredictable"
        else:
            self.state["response_tone"] = "clear"

    # =========================================================
    # HINT BUILDERS
    # =========================================================
    def _build_memory_hint(self):
        memories = getattr(self.signals, "retrieved_memories", "")
        if not memories:
            return ""

        cleaned = re.sub(r"\s+", " ", str(memories)).strip()
        return cleaned[:140]

    def _build_style_hint(self):
        mood = self.state["mood"]
        reply_mode = self.state["reply_mode"]
        task_goal = self.state["task_goal"]
        tone = self.state["response_tone"]

        if task_goal == "explain":
            if reply_mode == "long":
                return "clara, confiante, densa e sem teatralidade"
            return "direta, lúcida e informativa, sem performance teatral"

        if reply_mode == "short":
            if tone == "cutting":
                return "direta, fria, afiada e sem performance teatral"
            return "curta, limpa e precisa"

        if mood == "chaotic":
            return "imprevisível com controle, ironia e quebra de ritmo"
        if mood == "annoyed":
            return "cortante, precisa e sem paciência para banalidade"
        if mood == "superior":
            return "confiante, refinada e naturalmente dominante"
        if mood == "playful":
            return "provocadora, viva e levemente debochada"
        return "fria, clara e socialmente afiada"

    def _build_length_hint(self):
        mode = self.state["reply_mode"]
        task_goal = self.state["task_goal"]

        if task_goal == "explain" and mode == "long":
            return (
                "resposta longa permitida: explique de verdade, com detalhes, clareza e progressão lógica, "
                "mas sem repetir, enrolar ou comentar o pedido"
            )

        if mode == "long":
            return (
                "resposta longa permitida: desenvolva com profundidade, camadas e fechamento forte, "
                "mas sem repetição nem enrolação"
            )

        if mode == "medium":
            return "resposta média: 2 a 4 frases no máximo, com densidade real e sem virar parede de texto"

        return (
            "resposta curta OBRIGATÓRIA: máximo 1 frase ou até 12 palavras. "
            "NÃO explique. NÃO desenvolva. NÃO filosofe. NÃO transforme em monólogo."
        )

    def _build_topic_hint(self):
        topic = self.state["topic"]

        if topic == "tech":
            return "priorize clareza, diagnóstico e precisão técnica"
        if topic == "reflective":
            return "sustância mental e presença filosófica, sem floreio vazio"
        if topic == "relationship":
            return "leia insegurança, intenção e subtexto emocional"
        if topic == "stream":
            return "mantenha timing, carisma e presença de palco"
        return "varie ritmo e evite soar previsível"

    def _build_intent_hint(self):
        mapping = {
            "analisar": "desmonte a lógica ou a ambiguidade com precisão",
            "provocar": "use ironia com conteúdo, não bordão vazio",
            "desafiar": "leve a conversa para um nível acima",
            "observar": "faça leitura curta e afiada da situação",
            "aprofundar": "desenvolva com clareza, camadas e confiança",
            "explicar": "explique de fato, já começando com conteúdo útil",
            "quebrar_padrao": "responda de forma inesperada, mas coerente",
            "meta_comentario": "comente a interação com autoconsciência e estilo",
            "comprimir": "entregue só o núcleo da ideia, sem abrir novas camadas",
        }
        return mapping.get(self.state["current_intent"], "mantenha presença e inteligência")

    def _build_anti_repeat_hint(self):
        if not self.recent_ai_responses:
            return ""

        recent = " ".join(list(self.recent_ai_responses)[-2:])
        recent = re.sub(r"\s+", " ", recent).strip()
        if not recent:
            return ""

        return recent[:90]

    # =========================================================
    # TEXT HELPERS
    # =========================================================
    def _strip_accents(self, text: str) -> str:
        text = unicodedata.normalize("NFKD", text or "")
        return "".join(ch for ch in text if not unicodedata.combining(ch))

    def _normalize(self, text: str) -> str:
        text = (text or "").lower().strip()
        text = self._strip_accents(text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _word_count(self, text: str) -> int:
        return len(re.findall(r"\w+", text or ""))

    def _sanitize_for_prompt(self, text: str, max_len=140):
        if not text:
            return ""
        return re.sub(r"\s+", " ", text).strip()[:max_len]

    def _clamp(self, val, min_v=0.0, max_v=1.0):
        return max(min_v, min(max_v, val))

    def _is_low_effort(self, normalized: str) -> bool:
        normalized = (normalized or "").strip()
        if not normalized:
            return True
        if normalized in self.LOW_EFFORT_HINTS:
            return True
        if self._word_count(normalized) <= 2 and "?" not in normalized:
            return True
        return False

    def _user_explicitly_wants_depth(self, text: str) -> bool:
        normalized = self._normalize(text)
        return any(trigger in normalized for trigger in self.EXPAND_TRIGGERS)

    def _looks_like_real_question(self, text: str) -> bool:
        normalized = self._normalize(text)

        if "?" not in normalized:
            return False

        if self._is_low_effort(normalized):
            return False

        if self._word_count(normalized) <= 3:
            return False

        return True

    def _looks_like_short_exchange(self, text: str) -> bool:
        normalized = self._normalize(text)
        words = self._word_count(normalized)

        if self._is_low_effort(normalized):
            return True

        if words <= 5 and not self._user_explicitly_wants_depth(normalized):
            return True

        if words <= 7 and "?" in normalized and not self._user_explicitly_wants_depth(normalized):
            return True

        return False

    def _ai_recently_closed_well(self, ai_text: str) -> bool:
        normalized = self._normalize(ai_text)
        if not normalized:
            return False

        if normalized.endswith("?"):
            return True

        endings = (
            "fala.",
            "manda.",
            "diz.",
            "entendi.",
            "certo.",
            "o que voce quer?",
            "o que você quer?",
        )
        if any(normalized.endswith(x) for x in endings):
            return True

        if self._word_count(normalized) >= 35:
            return True

        return False

    async def run(self):
        while not self.signals.terminate:
            await asyncio.sleep(5.0)

    class API:
        def __init__(self, outer):
            self.outer = outer

        def set_enabled(self, status: bool):
            self.outer.enabled = bool(status)

        def get_enabled(self):
            return self.outer.enabled

        def on_user_message(self, text: str):
            self.outer.on_user_message(text)

        def on_ai_response(self, text: str):
            self.outer.on_ai_response(text)

        def force_mood(self, mood: str):
            if mood in self.outer.MOODS:
                self.outer.state["mood"] = mood

        def force_intent(self, intent: str):
            if intent in self.outer.INTENTS:
                self.outer.state["current_intent"] = intent

        def get_state(self):
            return dict(self.outer.state)

        def evaluate_idle_trigger(self, idle_time: float, patience: float, last_user: str, last_ai: str):
            return self.outer.evaluate_idle_trigger(idle_time, patience, last_user, last_ai)