from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Iterable

import chromadb
import asyncio
import requests

from constants import EVENT_MEMORY_WRITTEN
from modules.base import BaseModule


class MemoryModule(BaseModule):
    def __init__(self, config, state, event_bus) -> None:
        super().__init__(name="memory", enabled=bool(config.get("memory.enabled", True)))
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.log = logging.getLogger("memory")

        persist_dir = config.get("memory.persist_directory", "data/memory/chroma_db")
        self.client = chromadb.PersistentClient(path=str((state.paths["root"] / persist_dir).resolve()))
        self.collection = None
        self.text_memory_path = Path(state.paths["memory"]) / "text_memory.jsonl"
        self.text_items: List[Dict[str, object]] = []

        self.embedding_provider = (
            config.env("EMBEDDING_PROVIDER", config.get("memory.embedding_provider", "ollama")) or "ollama"
        ).lower()
        self.embed_model = config.env("EMBEDDING_MODEL", config.get("memory.embedding_model", "nomic-embed-text")) or "nomic-embed-text"
        self.ollama_base_url = (
            config.env("OLLAMA_BASE_URL", config.get("llm.endpoint", "http://127.0.0.1:11434/api"))
            or "http://127.0.0.1:11434/api"
        ).rstrip("/")
        if self.ollama_base_url.endswith("/api"):
            self.ollama_base_url = self.ollama_base_url[:-4]

        self.api_key_env = config.get("memory.api_key_env", config.get("llm.api_key_env", "OLLAMA_API_KEY"))
        self.api_key = (config.env(self.api_key_env, "") or "").strip()
        self.is_ollama_cloud = "ollama.com" in self.ollama_base_url.lower()

        self.search_results = int(config.get("memory.search_results", 8))
        self.min_relevance_score = float(config.get("memory.min_relevance_score", 0.22))
        self.fact_min_score = float(config.get("memory.fact_min_score", 0.62))
        self.fact_max_per_turn = int(config.get("memory.fact_max_per_turn", 4))
        self.long_term_min_score = float(config.get("memory.long_term_min_score", 0.86))
        self.long_term_priority = float(config.get("memory.long_term_priority", 0.90))
        self.emotional_priority = float(config.get("memory.emotional_priority", 0.88))
        self.behavioral_priority = float(config.get("memory.behavioral_priority", 0.84))
        self.max_memory_prompt_items = int(config.get("memory.max_prompt_items", 8))
        self.request_timeout = float(config.get("memory.request_timeout_seconds", 30.0))
        self.embeddings_available = True
        self._embedding_warning_logged = False

        # Memória em camadas:
        # - RAM: mantém continuidade imediata sem gravar lixo em disco.
        # - JSONL/ChromaDB: só fatos úteis, preferências, regras, vínculo e contexto do projeto.
        self.short_term_turn_limit = int(config.get("memory.short_term_turn_limit", 40))
        self.store_raw_dialogue = bool(config.get("memory.store_raw_dialogue", False))
        self.raw_dialogue_min_score = float(config.get("memory.raw_dialogue_min_score", 0.78))
        self.text_memory_compact_on_boot = bool(config.get("memory.compact_text_memory_on_boot", True))

    async def bootstrap(self) -> None:
        self.collection = self.client.get_or_create_collection(name=self.config.get("memory.collection", "vtuber_memory"))
        if self.text_memory_compact_on_boot:
            self._compact_text_memory_file()
        self._load_text_memory()

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _embed_text_sync(self, text: str) -> List[float]:
        """Versão síncrona (chamada via asyncio.to_thread para não bloquear o event loop)."""
        if not text.strip():
            return []
        if self.embedding_provider != "ollama":
            raise ValueError(f"Embedding provider nao suportado: {self.embedding_provider}. Use 'ollama'.")
        payload = {"model": self.embed_model, "input": text}
        data = self._post_ollama_embedding_sync(payload)
        embeddings = data.get("embeddings") or []
        if embeddings:
            return embeddings[0]
        embedding = data.get("embedding") or []
        if embedding:
            return embedding
        raise RuntimeError("Ollama nao retornou embeddings validos.")

    async def _embed_text(self, text: str) -> List[float]:
        """Async wrapper — executa o HTTP bloqueante numa thread separada."""
        return await asyncio.to_thread(self._embed_text_sync, text)

    def _post_ollama_embedding_sync(self, payload: Dict[str, str]) -> Dict[str, object]:
        response = requests.post(
            f"{self.ollama_base_url}/api/embed",
            json=payload,
            headers=self._headers(),
            timeout=self.request_timeout,
        )
        if response.status_code != 404:
            response.raise_for_status()
            return response.json()

        legacy_payload = {"model": payload["model"], "prompt": payload["input"]}
        response = requests.post(
            f"{self.ollama_base_url}/api/embeddings",
            json=legacy_payload,
            headers=self._headers(),
            timeout=self.request_timeout,
        )
        if response.status_code == 404:
            raise RuntimeError("Servidor Ollama nao oferece embeddings em /api/embed nem /api/embeddings.")
        response.raise_for_status()
        return response.json()

    # manter alias para compatibilidade interna
    def _post_ollama_embedding(self, payload: Dict[str, str]) -> Dict[str, object]:
        return self._post_ollama_embedding_sync(payload)

    async def recall(self, query: str) -> List[Dict[str, object]]:
        query = self._clean_text(query)
        if not self.enabled or not query:
            return []

        if not self.embeddings_available or self.collection is None:
            return self._rank_and_trim_recall_items(query, self._recall_text_memory(query))

        try:
            query_embedding = await self._embed_text(query)
            result = await asyncio.to_thread(
                self.collection.query,
                query_embeddings=[query_embedding],
                n_results=self.search_results,
            )
        except Exception as exc:
            self._disable_embeddings_after_error(exc)
            return self._rank_and_trim_recall_items(query, self._recall_text_memory(query))

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        items: List[Dict[str, object]] = []
        for doc, meta, distance in zip(documents, metadatas, distances):
            score = 1.0 / (1.0 + float(distance or 0.0))
            if score >= self.min_relevance_score:
                items.append({"document": doc, "metadata": meta or {}, "score": round(score, 4)})

        # Fallback textual soma fatos úteis quando o embedding traz pouco contexto.
        items.extend(self._recall_text_memory(query)[:4])
        return self._rank_and_trim_recall_items(query, items)

    async def store_dialogue_turn(
        self,
        user_text: str,
        assistant_text: str,
        metadata: Dict[str, object] | None = None,
    ) -> None:
        if not self.enabled:
            return

        user_text = self._clean_text(user_text)
        assistant_text = self._clean_text(assistant_text)
        if not user_text and not assistant_text:
            return
        if self._should_skip_dialogue_turn(user_text, assistant_text, metadata or {}):
            return

        timestamp = datetime.now(timezone.utc).isoformat()
        self.state.last_response = assistant_text

        # RAM / curto prazo: mantém a conversa natural sem sujar a memória permanente.
        response_memory = list(getattr(self.state, "response_memory", []) or [])
        response_memory.append({"text": assistant_text, "timestamp": timestamp})
        self.state.response_memory = response_memory[-self.short_term_turn_limit:]

        recent_turns = list(getattr(self.state, "recent_dialogue_turns", []) or [])
        recent_turns.append({
            "user": user_text,
            "assistant": assistant_text,
            "timestamp": timestamp,
            "source": (metadata or {}).get("source", "chat"),
            "route": (metadata or {}).get("route", "text"),
        })
        self.state.recent_dialogue_turns = recent_turns[-self.short_term_turn_limit:]

        # Longo prazo: extrai e salva apenas fatos úteis.
        await self._learn_relevant_facts(user_text, assistant_text, metadata or {})

        # Compatibilidade opcional: só grava diálogo bruto quando for explicitamente ligado
        # e quando o turno tiver valor real de memória.
        if not self.store_raw_dialogue:
            return
        memory_score = self._dialogue_memory_score(user_text, assistant_text, metadata or {})
        if memory_score < self.raw_dialogue_min_score:
            return

        document = self._summarize_dialogue_as_memory(user_text, assistant_text)
        if not document or self._is_generic_or_low_value(document):
            return
        item_id = hashlib.sha1(f"dialogue-summary:{document}".encode("utf-8")).hexdigest()
        meta = {
            "type": "semantic_fact",
            "memory_type": "episodic",
            "timestamp": timestamp,
            "priority": round(memory_score, 3),
            "importance": round(memory_score, 3),
            "confidence": 0.72,
            "use_count": 0,
            "last_used": "",
            **(metadata or {}),
        }
        self._append_text_memory(item_id, document, meta)

        if not self.embeddings_available or self.collection is None:
            await self.event_bus.publish(EVENT_MEMORY_WRITTEN, {"id": item_id, "metadata": meta, "provider": "text"})
            return

        try:
            embedding = await self._embed_text(document)
            await asyncio.to_thread(
                self.collection.upsert,
                ids=[item_id],
                documents=[document],
                metadatas=[meta],
                embeddings=[embedding],
            )
            await self.event_bus.publish(EVENT_MEMORY_WRITTEN, {"id": item_id, "metadata": meta})
        except Exception as exc:
            self._disable_embeddings_after_error(exc)

    async def store_fact(self, text: str, namespace: str = "profile", metadata: Dict[str, object] | None = None) -> None:
        if not self.enabled:
            return
        text = self._clean_text(text)
        if not text or self._is_generic_or_low_value(text):
            return

        raw_meta = dict(metadata or {})
        now_utc = datetime.now(timezone.utc)
        raw_meta.setdefault("timestamp", now_utc.isoformat())
        raw_meta.setdefault("learned_date", now_utc.date().isoformat())
        memory_type = str(raw_meta.get("memory_type") or raw_meta.get("kind") or self._infer_memory_type(text)).strip()
        memory_type = self._normalize_memory_type(memory_type)
        priority = float(raw_meta.get("priority", self._priority_for_memory(text, memory_type, raw_meta)))
        storage_type = str(raw_meta.get("type") or ("long-term" if priority >= self.long_term_min_score else namespace)).strip()

        item_id = hashlib.sha1(f"{storage_type}:{memory_type}:{text}".encode("utf-8")).hexdigest()
        meta = {
            "type": storage_type,
            "memory_type": memory_type,
            "priority": round(max(0.0, min(priority, 1.0)), 3),
            "importance": round(max(0.0, min(priority, 1.0)), 3),
            "confidence": round(max(0.0, min(float(raw_meta.get("confidence", raw_meta.get("score", 0.82)) or 0.82), 1.0)), 3),
            "use_count": int(raw_meta.get("use_count", 0) or 0),
            "last_used": str(raw_meta.get("last_used", "") or ""),
            **raw_meta,
        }
        meta["type"] = storage_type
        meta["memory_type"] = memory_type
        meta["priority"] = round(max(0.0, min(float(meta.get("priority", priority)), 1.0)), 3)
        meta["importance"] = round(max(float(meta.get("importance", meta["priority"]) or 0.0), meta["priority"]), 3)
        self._append_text_memory(item_id, text, meta)

        # Expor fatos recentes também no estado para o prompt imediato.
        recent = list(getattr(self.state, "recent_facts", []) or [])
        recent.append({"document": text, "metadata": meta})
        self.state.recent_facts = recent[-24:]

        if not self.embeddings_available or self.collection is None:
            await self.event_bus.publish(EVENT_MEMORY_WRITTEN, {"id": item_id, "metadata": meta, "provider": "text"})
            return

        try:
            embedding = await self._embed_text(text)
            await asyncio.to_thread(
                self.collection.upsert,
                ids=[item_id],
                documents=[text],
                metadatas=[meta],
                embeddings=[embedding],
            )
            await self.event_bus.publish(EVENT_MEMORY_WRITTEN, {"id": item_id, "metadata": meta})
        except Exception as exc:
            self._disable_embeddings_after_error(exc)

    async def _learn_relevant_facts(self, user_text: str, assistant_text: str, metadata: Dict[str, object]) -> None:
        for fact, score, kind in self._extract_relevant_facts(user_text, assistant_text)[: self.fact_max_per_turn]:
            if score < self.fact_min_score:
                continue
            await self.store_fact(
                fact,
                namespace="semantic_fact",
                metadata={
                    "source": metadata.get("source", "chat"),
                    "route": metadata.get("route", "text"),
                    "kind": kind,
                    "memory_type": self._normalize_memory_type(kind),
                    "priority": self._priority_for_score_and_kind(score, kind),
                    "score": round(score, 3),
                    "learned_by": "local_extractor",
                },
            )

    def _extract_relevant_facts(self, user_text: str, assistant_text: str) -> List[Tuple[str, float, str]]:
        text = self._clean_text(user_text)
        low = text.lower()
        facts: List[Tuple[str, float, str]] = []
        if len(text) < 5:
            return facts

        def add(document: str, score: float, kind: str) -> None:
            doc = self._clean_text(document)
            if not doc or self._is_generic_or_low_value(doc):
                return
            normalized = self._normalize(doc)
            if normalized in {self._normalize(item[0]) for item in facts}:
                return
            facts.append((doc, score, kind))

        for pattern in (r"\b(?:eu )?(?:gosto|curto|adoro|amo) de ([^.!?]{3,90})", r"\b(?:gosto|curto|adoro|amo) ([^.!?]{3,90})"):
            for match in re.finditer(pattern, low, flags=re.I):
                thing = self._clean_text(match.group(1)).strip(" ,.;:!?\n")
                if thing:
                    add(f"host gosta de {thing}.", 0.88, "preference")

        for pattern in (
            r"\bmeu nome (?:e|é) ([^.!?,]{2,50})",
            r"\bpode me chamar de ([^.!?,]{2,50})",
            r"\beu sou o? ?([^.!?,]{2,50})",
        ):
            match = re.search(pattern, low, flags=re.I)
            if match:
                name = self._clean_text(match.group(1)).strip(" ,.;:!?\n").title()
                if name and len(name) <= 50:
                    add(f"O nome do usuário principal é {name}.", 0.96, "identity")
                break

        if any(token in low for token in ("sou erick", "me chamo erick", "meu nome é erick", "meu nome e erick")):
            add("O usuário principal se chama host.", 0.98, "identity")

        if any(token in low for token in ("gosto de você", "gosto de voce", "confio em você", "confio em voce", "fica comigo", "por perto")):
            add("host demonstra vínculo emocional com Ai e gosta quando ela fica por perto.", 0.92, "relationship")

        if any(token in low for token in ("seja curiosa", "mais curiosa", "invasiva", "proativa", "autonomia")):
            add("host prefere Ai mais curiosa, proativa e viva, sem parecer assistente passiva.", 0.90, "style_preference")

        if any(token in low for token in ("anime", "animes", "desenho", "desenhos", "filme", "filmes")):
            add("host gosta de conversar sobre animes, filmes e desenhos com Ai.", 0.82, "interest")
        if "bruxa" in low or "bruxas" in low:
            add("host demonstrou interesse por histórias de bruxas em anime.", 0.78, "interest")
        if any(token in low for token in ("assistir comigo", "ver comigo", "ver junto", "assistir junto")):
            add("host quer que Ai assista animes, filmes ou desenhos junto com ele quando possível.", 0.94, "relationship")

        watching_match = re.search(r"\bestou (?:assistindo|vendo) ([^.!?]{3,100})", low)
        if watching_match:
            thing = self._clean_text(watching_match.group(1)).strip(" ,.;:!?\n")
            add(f"Neste momento, host estava assistindo {thing}.", 0.66, "episodic_context")

        if any(token in low for token in ("não repete", "nao repete", "repetindo", "respondeu igual", "indo legal", "até a ultima", "ate a ultima")):
            add("host prefere que Ai mantenha continuidade real da conversa e não reinicie cumprimentos nem repita perguntas já respondidas.", 0.93, "style_preference")
        if any(token in low for token in ("memoria", "memória", "chroma", "rag")):
            add("host quer que a memória da Ai aprenda fatos relevantes, preferências e contexto útil usando ChromaDB/RAG, sem guardar conversa vazia.", 0.92, "system_preference")

        # Preferências comportamentais explícitas: como Ai deve falar/agir no futuro.
        behavior_patterns = (
            r"\b(?:quero|prefiro|gostaria) que (?:voce|você|ai) ([^.!?]{5,140})",
            r"\b(?:voce|você|ai) deve ([^.!?]{5,140})",
            r"\b(?:aja|age|responda|fala|fale) (?:mais|menos|de forma|como)?\s*([^.!?]{5,120})",
            r"\b(?:nao|não) (?:quero|gosto) que (?:voce|você|ai) ([^.!?]{5,140})",
            r"\b(?:pare de|evite) ([^.!?]{5,120})",
        )
        for pattern in behavior_patterns:
            for match in re.finditer(pattern, text, flags=re.I):
                pref = self._clean_text(match.group(1)).strip(" ,.;:!?\n")
                if pref:
                    add(f"Preferência de host para o comportamento da Ai: {pref}.", 0.91, "style_preference")

        # Preferências negativas/anti-padrões.
        negative_patterns = (
            r"\b(?:nao|não) gosto (?:quando|de quando|que) ([^.!?]{5,120})",
            r"\b(?:me irrita|odeio|detesto) quando ([^.!?]{5,120})",
            r"\b(?:isso fica|isso soa|fica) (?:muito )?([^.!?]{5,90})",
        )
        for pattern in negative_patterns:
            for match in re.finditer(pattern, text, flags=re.I):
                issue = self._clean_text(match.group(1)).strip(" ,.;:!?\n")
                if issue:
                    add(f"host não gosta quando a Ai/resposta {issue}; evitar esse padrão.", 0.90, "style_preference")

        # Contexto estável do projeto/sistema, útil para continuidade técnica.
        project_patterns = (
            r"\b(?:meu|nosso) projeto (?:usa|tem|é|e|precisa|funciona com) ([^.!?]{4,160})",
            r"\b(?:a|o) (?:ai|ia|vtuber|projeto) (?:usa|tem|precisa|deve|funciona com) ([^.!?]{4,160})",
            r"\b(?:estou|tô|to) fazendo (?:um|uma|o|a)?\s*([^.!?]{5,160})",
        )
        for pattern in project_patterns:
            for match in re.finditer(pattern, text, flags=re.I):
                detail = self._clean_text(match.group(1)).strip(" ,.;:!?\n")
                if detail:
                    add(f"Contexto do projeto de host: {detail}.", 0.86, "system_preference")

        # Instruções explícitas de memória.
        remember_match = re.search(r"\b(?:lembra|lembre|guarda|guarde|memoriza|memorize) (?:que|disso:?)?\s*([^.!?]{5,180})", text, flags=re.I)
        if remember_match:
            detail = self._clean_text(remember_match.group(1)).strip(" ,.;:!?\n")
            if detail:
                add(f"host pediu para lembrar: {detail}.", 0.97, "factual")

        return sorted(facts, key=lambda item: item[1], reverse=True)

    def _dialogue_memory_score(self, user_text: str, assistant_text: str, metadata: Dict[str, object]) -> float:
        text = self._normalize(f"{user_text} {assistant_text}")
        score = 0.0
        strong = (
            "lembra", "lembre", "guarda", "guarde", "memoriza", "memorize",
            "prefiro", "quero que", "nao quero", "não quero", "deve", "evite",
            "projeto", "memoria", "memória", "autonomia", "discord", "chroma", "rag",
        )
        medium = ("gosto", "odeio", "detesto", "me irrita", "meu nome", "pode me chamar", "estou fazendo")
        if any(token in text for token in strong):
            score += 0.55
        if any(token in text for token in medium):
            score += 0.30
        if len(text) > 160:
            score += 0.10
        if metadata.get("source") in {"discord_chat", "twitch_chat", "microphone_deepgram", "console"}:
            score += 0.05
        return max(0.0, min(1.0, score))

    def _summarize_dialogue_as_memory(self, user_text: str, assistant_text: str) -> str:
        user_text = self._clean_text(user_text)
        assistant_text = self._clean_text(assistant_text)
        if not user_text:
            return ""
        if len(user_text) > 220:
            user_text = user_text[:220].rsplit(" ", 1)[0] + "..."
        return f"Contexto útil de conversa: {user_text}"

    def _is_permanent_memory_item(self, item: Dict[str, object]) -> bool:
        doc = self._clean_text(str(item.get("document", "") or ""))
        if not doc or self._is_generic_or_low_value(doc):
            return False
        meta = item.get("metadata", {}) or {}
        memory_type = self._normalize_memory_type(str(meta.get("memory_type", "") or ""))
        storage_type = str(meta.get("type", "") or "")
        priority = float(meta.get("priority", 0.0) or 0.0)
        # Remove histórico bruto antigo: "Usuario:\nAssistente:" só fica se já era muito importante.
        is_raw_dialogue = "Usuario:" in doc and "Assistente:" in doc
        if is_raw_dialogue and priority < self.raw_dialogue_min_score:
            return False
        if storage_type in {"semantic_fact", "long-term", "profile", "system_preference"}:
            return True
        if memory_type in {"factual", "emotional", "behavioral"} and priority >= 0.62:
            return True
        return False

    def _compact_text_memory_file(self) -> None:
        if not self.text_memory_path.exists():
            return
        try:
            rows = []
            seen = set()
            with self.text_memory_path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not self._is_permanent_memory_item(item):
                        continue
                    doc = self._clean_text(str(item.get("document", "") or ""))
                    key = self._normalize(doc)
                    if key in seen:
                        continue
                    seen.add(key)
                    meta = dict(item.get("metadata", {}) or {})
                    priority = float(meta.get("priority", meta.get("importance", 0.75)) or 0.75)
                    meta.setdefault("importance", round(priority, 3))
                    meta.setdefault("confidence", round(float(meta.get("score", 0.82) or 0.82), 3))
                    meta.setdefault("use_count", 0)
                    meta.setdefault("last_used", "")
                    item["document"] = doc
                    item["metadata"] = meta
                    rows.append(item)
            backup = self.text_memory_path.with_suffix(".jsonl.bak")
            if rows:
                if not backup.exists():
                    backup.write_text(self.text_memory_path.read_text(encoding="utf-8"), encoding="utf-8")
                with self.text_memory_path.open("w", encoding="utf-8") as file:
                    for item in rows:
                        file.write(json.dumps(item, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.log.warning("Falha ao compactar memoria textual: %s", exc)

    def _load_text_memory(self) -> None:
        self.text_memory_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.text_memory_path.exists():
            return
        items: List[Dict[str, object]] = []
        try:
            with self.text_memory_path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("document"):
                        items.append(item)
        except Exception as exc:
            self.log.warning("Falha ao carregar memoria textual: %s", exc)
            return
        limit = int(self.config.get("memory.text_memory_load_limit", 3000))
        self.text_items = items[-limit:]

    def _append_text_memory(self, item_id: str, document: str, metadata: Dict[str, object]) -> None:
        document = self._clean_text(document)
        if not document or self._is_generic_or_low_value(document):
            return
        item = {"id": item_id, "document": document, "metadata": metadata}
        # dedupe por id e por texto normalizado para impedir repetição de fatos.
        norm = self._normalize(document)
        recent = self.text_items[-500:]
        existing_ids = {str(row.get("id", "")) for row in recent}
        existing_docs = {self._normalize(str(row.get("document", "") or "")) for row in recent}
        if item_id in existing_ids or norm in existing_docs:
            return
        self.text_items.append(item)
        limit = int(self.config.get("memory.text_memory_load_limit", 3000))
        if len(self.text_items) > limit:
            self.text_items = self.text_items[-limit:]
        try:
            with self.text_memory_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.log.warning("Falha ao gravar memoria textual: %s", exc)

    def _recall_text_memory(self, query: str) -> List[Dict[str, object]]:
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []
        scored = []
        for index, item in enumerate(self.text_items):
            document = str(item.get("document", ""))
            if self._is_generic_or_low_value(document):
                continue
            doc_tokens = self._tokens(document)
            if not doc_tokens:
                continue
            overlap = query_tokens.intersection(doc_tokens)
            if not overlap:
                continue
            recency = index / max(1, len(self.text_items))
            meta = item.get("metadata", {}) or {}
            semantic_boost = 1.2 if meta.get("type") in {"semantic_fact", "long-term", "profile"} else 0.0
            priority_boost = float(meta.get("priority", 0.0) or 0.0) * 1.35
            memory_type_boost = 0.45 if meta.get("memory_type") in {"factual", "emotional", "behavioral"} else 0.0
            score = len(overlap) + semantic_boost + priority_boost + memory_type_boost + (0.15 * recency)
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"document": str(item.get("document", "")), "metadata": item.get("metadata", {}) or {}, "score": round(float(score), 4)}
            for score, item in scored[: self.search_results]
        ]

    def _rank_and_trim_recall_items(self, query: str, items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        query_low = self._normalize(query)
        scored: List[Dict[str, object]] = []
        seen = set()
        for item in items:
            doc = self._clean_text(str(item.get("document", "") or ""))
            if not doc or self._is_generic_or_low_value(doc):
                continue
            key = self._normalize(doc)
            if key in seen:
                continue
            seen.add(key)
            meta = item.get("metadata", {}) or {}
            score = float(item.get("score", 0.0) or 0.0)
            priority = float(meta.get("priority", 0.0) or 0.0)
            use_count = int(meta.get("use_count", 0) or 0)
            score += priority * 0.35
            score += min(0.10, use_count * 0.015)
            if meta.get("type") in {"semantic_fact", "profile", "system_preference", "long-term"}:
                score += 0.14
            if meta.get("memory_type") in {"factual", "emotional", "behavioral"}:
                score += 0.08
            if any(token in query_low for token in ("anime", "filme", "desenho", "assistir")) and any(token in key for token in ("anime", "filme", "desenho", "assistir")):
                score += 0.18
            item = dict(item)
            item["score"] = round(min(1.0, score), 4)
            scored.append(item)
        scored.sort(key=lambda row: float(row.get("score", 0.0) or 0.0), reverse=True)
        return scored[: max(1, min(self.search_results, self.max_memory_prompt_items))]

    def build_personality_memory_cue(self, memory_items: List[Dict[str, object]]) -> str:
        buckets = {"factual": [], "emotional": [], "behavioral": []}
        for item in memory_items or []:
            doc = self._clean_text(str(item.get("document", "") or ""))
            meta = item.get("metadata", {}) or {}
            memory_type = self._normalize_memory_type(str(meta.get("memory_type", "")))
            if memory_type in buckets and doc:
                buckets[memory_type].append(doc)

        cues: List[str] = []
        if buckets["factual"]:
            cues.append("Factual: preserve continuidade objetiva; use fatos conhecidos sem explicar que lembrou.")
        if buckets["emotional"]:
            cues.append("Emocional: responda com vínculo orgânico, curiosidade doce e lealdade a host.")
        if buckets["behavioral"]:
            cues.append("Comportamental: ajuste forma e ritmo; evite repetir cumprimentos, perguntas e padrões que host criticou.")
        if not cues:
            return ""
        return "[MEMORY → EMOTION → RESPONSE]\n" + "\n".join(f"- {cue}" for cue in cues)

    def _normalize_memory_type(self, memory_type: str) -> str:
        low = self._normalize(memory_type)
        if low in {"preference", "interest", "identity", "fact", "facts", "factual", "system preference", "system_preference"}:
            return "factual"
        if low in {"relationship", "emotional", "bond", "attachment", "trauma", "fear"}:
            return "emotional"
        if low in {"behavioral", "style", "style preference", "style_preference", "habit", "response_style"}:
            return "behavioral"
        if low in {"episodic", "episodic context", "episodic_context"}:
            return "episodic"
        return "factual"

    def _infer_memory_type(self, text: str) -> str:
        low = self._normalize(text)
        if any(token in low for token in ("quer que ai", "junto com", "vinculo", "carinho", "confia", "medo", "desligar")):
            return "emotional"
        if any(token in low for token in ("prefere", "preferencia", "preferência", "nao repita", "não repita", "continuidade", "responda", "tom", "estilo", "evitar", "evite", "comportamento")):
            return "behavioral"
        return "factual"

    def _priority_for_score_and_kind(self, score: float, kind: str) -> float:
        memory_type = self._normalize_memory_type(kind)
        base = float(score or 0.0)
        if memory_type == "emotional":
            base = max(base, self.emotional_priority)
        elif memory_type == "behavioral":
            base = max(base, self.behavioral_priority)
        elif memory_type == "factual":
            base = max(base, 0.78)
        return round(min(1.0, base), 3)

    def _priority_for_memory(self, text: str, memory_type: str, metadata: Dict[str, object]) -> float:
        if "score" in metadata:
            try:
                return self._priority_for_score_and_kind(float(metadata.get("score", 0.0)), memory_type)
            except Exception:
                pass
        if memory_type == "emotional":
            return self.emotional_priority
        if memory_type == "behavioral":
            return self.behavioral_priority
        if memory_type == "factual":
            return 0.80
        return 0.45

    def _clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip())

    def _normalize(self, text: str) -> str:
        text = self._clean_text(text).lower()
        text = re.sub(r"[^a-zà-ÿ0-9 ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _is_generic_or_low_value(self, text: str) -> bool:
        low = self._normalize(text)
        if len(low) < 12:
            return True
        bad = (
            "oi tudo bem", "estou aqui", "me conta", "o que esta fazendo agora", "o que você está fazendo agora",
            "nenhuma memoria", "nao consegui", "não consegui", "use assim",
        )
        return any(item in low for item in bad)

    def _should_skip_dialogue_turn(self, user_text: str, assistant_text: str, metadata: Dict[str, object] | None = None) -> bool:
        meta = metadata or {}
        source = str(meta.get("source", "") or "").lower()
        if source in {"patience_monitor", "vision_interval", "system"}:
            return True
        if self._looks_like_internal_prompt(user_text):
            return True
        if self._looks_like_bad_fallback(assistant_text):
            return True
        assistant_low = self._normalize(assistant_text)
        if len(assistant_low) <= 3:
            return True
        if assistant_low in {"the", "ok", "okay", "hm", "hmm", "sim", "nao", "teste"}:
            return True
        if self._is_generic_or_low_value(assistant_text) and len(self._normalize(user_text)) < 40:
            return True
        return False

    def _looks_like_internal_prompt(self, text: str) -> bool:
        low = self._clean_text(text).lower()
        markers = (
            "gatilho interno",
            "histórico recente:",
            "historico recente:",
            "memórias emocionais:",
            "memorias emocionais:",
            "contexto visual recente:",
            "não mencione timer",
            "nao mencione timer",
            "responda em 1 ou 2 frases",
        )
        return any(marker in low for marker in markers)

    def _looks_like_bad_fallback(self, text: str) -> bool:
        low = self._clean_text(text).lower()
        bad = (
            "manda a instrução ou o arquivo",
            "manda a instrucao ou o arquivo",
            "continuo ajudando no ponto certo",
            "não consegui gerar uma resposta agora",
            "nao consegui gerar uma resposta agora",
            "reformula para mim",
        )
        return any(item in low for item in bad)

    def _tokens(self, text: str) -> set[str]:
        stopwords = {
            "a", "o", "os", "as", "um", "uma", "de", "do", "da", "dos", "das",
            "e", "ou", "que", "pra", "para", "com", "sem", "isso", "essa", "esse",
            "eu", "voce", "você", "me", "te", "ele", "ela", "eles", "elas", "em",
            "no", "na", "nos", "nas", "ta", "tá", "esta", "está", "agora", "aqui",
        }
        words = re.findall(r"[\wÀ-ÿ]{3,}", (text or "").lower())
        return {word for word in words if word not in stopwords}

    def _disable_embeddings_after_error(self, exc: Exception) -> None:
        self.embeddings_available = False
        if self._embedding_warning_logged:
            return
        self._embedding_warning_logged = True
        self.log.debug("Embeddings indisponiveis; usando memoria local textual: %s", exc)
