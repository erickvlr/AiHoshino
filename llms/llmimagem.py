from __future__ import annotations

import json
from typing import Any, Dict, List

import requests

from constants import EVENT_LLM_IMAGE_DONE


class LLMImagem:
    def __init__(self, config, state, custom_prompt, injections, plugin_manager, memory, event_bus) -> None:
        self.config = config
        self.state = state
        self.custom_prompt = custom_prompt
        self.injections = injections
        self.plugin_manager = plugin_manager
        self.memory = memory
        self.event_bus = event_bus

        base_url = config.env(
            config.get("llm_image.api_base_env", "OLLAMA_BASE_URL"),
            config.get("llm.endpoint", "http://127.0.0.1:11434/api"),
        )
        self.base_url = (base_url or "http://127.0.0.1:11434/api").rstrip("/")
        self.root_url = self.base_url[:-4] if self.base_url.endswith("/api") else self.base_url

        self.model = config.get("llm_image.model", config.get("llm.model", "gemma3:27b-cloud"))
        raw_candidates = config.get("llm_image.model_candidates", []) or []
        self.model_candidates = [str(item).strip() for item in raw_candidates if str(item).strip()]
        if self.model not in self.model_candidates:
            self.model_candidates.insert(0, self.model)

        self.request_timeout = float(config.get("llm_image.request_timeout_seconds", 90.0))
        self.try_openai_compatible = bool(config.get("llm_image.try_openai_compatible", False))
        self.api_key_env = config.get("llm_image.api_key_env", config.get("llm.api_key_env", "OLLAMA_API_KEY"))
        self.api_key = (config.env(self.api_key_env, "") or "").strip()

    async def describe(
        self,
        user_text: str,
        image_urls: List[str] | None = None,
        extra_context: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        images = [item for item in (image_urls or []) if item]
        if not images:
            return {"text": "Nao recebi imagem para analisar.", "memory_items": [], "raw": {}}

        extra_context = extra_context or {}
        memory_items = await self.memory.recall(user_text)
        plugin_context = {}
        if hasattr(self.plugin_manager, "build_runtime_context"):
            plugin_context = await self.plugin_manager.build_runtime_context(user_text)
        system_prompt = self.custom_prompt.build_image_prompt(
            extra_context=extra_context,
            memory_items=memory_items,
            runtime_context=plugin_context if isinstance(plugin_context, dict) else {"plugin_context": plugin_context},
        )
        runtime_context = await self._build_runtime_context(user_text, memory_items, extra_context, plugin_context=plugin_context)

        raw = self._request_with_fallbacks(system_prompt, runtime_context, images)
        text = self._extract_text(raw)

        result = {
            "text": text,
            "memory_items": memory_items,
            "raw": raw,
        }
        await self.event_bus.publish(EVENT_LLM_IMAGE_DONE, result)
        return result

    def _request_with_fallbacks(self, system_prompt: str, runtime_context: str, images: List[str]) -> Dict[str, Any]:
        last_error: Exception | None = None
        for model_name in self.model_candidates:
            builders = [self._ollama_native_payload]
            if self.try_openai_compatible:
                builders.append(self._openai_compatible_payload)
            for builder in builders:
                endpoint, payload, parser = builder(model_name, system_prompt, runtime_context, images)
                try:
                    response = requests.post(
                        endpoint,
                        json=payload,
                        headers=self._headers(),
                        timeout=self.request_timeout,
                    )
                    response.raise_for_status()
                    raw = response.json()
                    raw["_vision_model_used"] = model_name
                    raw["_vision_endpoint_used"] = endpoint
                    raw["_vision_parser"] = parser
                    return raw
                except Exception as exc:
                    last_error = exc
                    continue

        raise RuntimeError(f"Falha na visao com todos os endpoints/modelos candidatos: {last_error}")

    def _ollama_native_payload(
        self,
        model_name: str,
        system_prompt: str,
        runtime_context: str,
        images: List[str],
    ) -> tuple[str, Dict[str, Any], str]:
        normalized_images = [self._normalize_image_payload(item) for item in images]
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": runtime_context, "images": normalized_images},
            ],
            "stream": False,
            "options": {
                "temperature": float(config_get(self.config, "llm_image.temperature", 0.2)),
                "num_predict": int(config_get(self.config, "llm_image.max_tokens", 180)),
            },
        }
        return f"{self.root_url}/api/chat", payload, "ollama"

    def _openai_compatible_payload(
        self,
        model_name: str,
        system_prompt: str,
        runtime_context: str,
        images: List[str],
    ) -> tuple[str, Dict[str, Any], str]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": runtime_context}]
        for image_b64 in images:
            image_b64 = self._normalize_image_payload(image_b64)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                }
            )
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "stream": False,
            "temperature": float(config_get(self.config, "llm_image.temperature", 0.2)),
            "max_tokens": int(config_get(self.config, "llm_image.max_tokens", 180)),
        }
        return f"{self.root_url}/v1/chat/completions", payload, "openai"

    def _extract_text(self, raw: Dict[str, Any]) -> str:
        message = raw.get("message")
        if isinstance(message, dict):
            content = message.get("content", "")
            if isinstance(content, str):
                return content.strip()

        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            msg = (choices[0] or {}).get("message", {})
            content = msg.get("content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("text"):
                        parts.append(str(item["text"]))
                return "\n".join(parts).strip()

        return ""

    def _normalize_image_payload(self, image_value: str) -> str:
        image_value = str(image_value or "").strip()
        if image_value.startswith("data:image") and "," in image_value:
            return image_value.split(",", 1)[1].strip()
        return image_value

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _build_runtime_context(
        self,
        user_text: str,
        memory_items: List[Dict[str, Any]],
        extra_context: Dict[str, Any],
        plugin_context: Dict[str, Any] | str | None = None,
    ) -> str:
        if plugin_context is None:
            plugin_context = {}
            if hasattr(self.plugin_manager, "build_runtime_context"):
                plugin_context = await self.plugin_manager.build_runtime_context(user_text)
        injections_text = ""

        if hasattr(self.injections, "render"):
            injections_text = self.injections.render()

        memory_block = ""
        if memory_items:
            memory_lines = [item.get("document", "") for item in memory_items if item.get("document")]
            if memory_lines:
                memory_block = "\n".join(memory_lines[:4])

        parts: List[str] = []
        if memory_block:
            parts.append(f"[MEMORIA RELEVANTE]\n{memory_block}")
        if plugin_context:
            parts.append("[CONTEXTO DE PLUGINS]\n" + json.dumps(plugin_context, ensure_ascii=False, indent=2))
        if injections_text:
            parts.append(f"[INJECOES]\n{injections_text}")
        if extra_context:
            parts.append("[CONTEXTO EXTRA]\n" + json.dumps(extra_context, ensure_ascii=False, indent=2))

        parts.append(
            "[MODO VISUAL]\n"
            "Voce esta analisando uma captura de tela ou imagem como Ai.\n"
            "Use a imagem, o contexto e a memoria como percepcao operacional.\n"
            "Priorize elementos importantes da tela, texto relevante, intencao do host e risco evidente.\n"
            "Nao invente nada fora do que realmente consegue inferir.\n"
            "Seja curta, util, curiosa e coerente com a personalidade da androide."
        )
        parts.append(f"[PEDIDO DO USUARIO]\n{user_text}")
        return "\n\n".join(parts)


def config_get(config, key: str, default: Any) -> Any:
    value = config.get(key, default)
    return default if value is None else value
