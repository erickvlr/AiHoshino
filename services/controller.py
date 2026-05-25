from __future__ import annotations

import asyncio
import base64
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import webbrowser
import fnmatch
import json
import tempfile
import zipfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List
from urllib.parse import quote_plus

from constants import EVENT_CONTROLLER_ACTION, ROOT_DIR


class ControllerService:
    """Controle local seguro para navegador e aplicativos permitidos."""

    def __init__(self, config, state, event_bus) -> None:
        self.config = config
        self.state = state
        self.event_bus = event_bus
        self.enabled = bool(config.get("controller.enabled", True))
        self.blacklist_path = ROOT_DIR / "black.list"
        self._ensure_blacklist_file()


    def _ensure_blacklist_file(self) -> None:
        if not self.blacklist_path.exists():
            self.blacklist_path.write_text(
                "# black.list - uma regra por linha.\n"
                "# Se uma palavra/frase aparecer em ação, URL, comando, arquivo ou texto, o controller bloqueia.\n"
                "# Exemplos seguros para começar:\n"
                "format c:\n"
                "del /f\n"
                "rm -rf\n"
                "shutdown\n"
                "powershell -enc\n"
                "reg delete\n",
                encoding="utf-8",
            )

    def _blacklist_terms(self) -> list[str]:
        try:
            return [
                line.strip().lower()
                for line in self.blacklist_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        except Exception:
            return []

    def _assert_not_blacklisted(self, *parts: Any) -> None:
        text = " ".join(str(p or "") for p in parts).lower()
        for term in self._blacklist_terms():
            if term and term in text:
                raise RuntimeError(f"Ação bloqueada pela black.list: {term}")

    def permissions(self) -> Dict[str, bool]:
        """Retorna permissoes efetivas do controller."""
        state_permissions = getattr(self.state, "controller_permissions", {}) or {}
        config_permissions = {
            "browser": bool(self.config.get("controller.permissions.browser", True)),
            "applications": bool(self.config.get("controller.permissions.applications", True)),
            "files": bool(self.config.get("controller.permissions.files", False)),
            "system_keys": bool(self.config.get("controller.permissions.system_keys", False)),
            "network": bool(self.config.get("controller.permissions.network", True)),
        }
        merged = dict(config_permissions)
        for key, value in state_permissions.items():
            if key in merged:
                merged[key] = bool(merged[key] or value)
            else:
                merged[key] = bool(value)
        self.state.controller_permissions = merged
        return merged

    async def open_url(self, url: str) -> Dict[str, Any]:
        self._ensure_enabled("browser")
        self._assert_not_blacklisted("open_url", url)
        target = self._normalize_url(url)
        if not self._open_external_target(target):
            raise RuntimeError(f"Nao consegui abrir a URL: {target}")
        payload = {"ok": True, "action": "open_url", "target": target}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def open_browser(self, url: str | None = None) -> Dict[str, Any]:
        self._ensure_enabled("browser")
        self._assert_not_blacklisted("open_browser", url or "")
        target = self._normalize_url(url or self.config.get("controller.default_browser_url", "https://www.google.com"))
        if not self._open_external_target(target):
            raise RuntimeError(f"Nao consegui abrir o navegador em: {target}")
        payload = {"ok": True, "action": "open_browser", "target": target}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def search_google(self, query: str) -> Dict[str, Any]:
        self._ensure_enabled("browser")
        self._assert_not_blacklisted("search_google", query)
        clean_query = str(query or "").strip()
        if not clean_query:
            raise RuntimeError("Pesquisa vazia.")
        target = f"https://www.google.com/search?q={quote_plus(clean_query)}"
        if not self._open_external_target(target):
            raise RuntimeError(f"Nao consegui abrir a pesquisa: {clean_query}")
        payload = {"ok": True, "action": "search_google", "target": target, "query": clean_query}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def search_youtube(self, query: str) -> Dict[str, Any]:
        self._ensure_enabled("browser")
        self._assert_not_blacklisted("search_youtube", query)
        clean_query = self._normalize_media_query(query)
        if not clean_query:
            raise RuntimeError("Pesquisa do YouTube vazia.")
        target = f"https://www.youtube.com/results?search_query={quote_plus(clean_query)}"
        if not self._open_external_target(target):
            raise RuntimeError(f"Nao consegui abrir o YouTube com: {clean_query}")
        payload = {"ok": True, "action": "search_youtube", "target": target, "query": clean_query}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def search_spotify(self, query: str) -> Dict[str, Any]:
        self._ensure_enabled("browser")
        self._assert_not_blacklisted("search_spotify", query)
        clean_query = self._normalize_media_query(query)
        if not clean_query:
            raise RuntimeError("Pesquisa do Spotify vazia.")
        uri = "spotify:search:" + quote_plus(clean_query)
        opened = self._open_external_target(uri)
        target = uri
        if not opened:
            target = f"https://open.spotify.com/search/{quote_plus(clean_query)}"
            opened = self._open_external_target(target)
        if not opened:
            raise RuntimeError(f"Nao consegui abrir o Spotify com: {clean_query}")
        payload = {"ok": True, "action": "search_spotify", "target": target, "query": clean_query}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def play_music(self, query: str, provider: str | None = None) -> Dict[str, Any]:
        provider_key = " ".join(str(provider or "").lower().split())
        clean_query = self._normalize_media_query(query)
        if not clean_query:
            clean_query = "musica calma relaxante"
        if provider_key in {"spotify", "spoty", "spot", "spoti"}:
            result = await self.search_spotify(clean_query)
            result["action"] = "play_music"
            result["provider"] = "spotify"
            return result
        if provider_key in {"youtube", "yt", "youtube music", "musica youtube"}:
            result = await self.search_youtube(clean_query)
            result["action"] = "play_music"
            result["provider"] = "youtube"
            return result

        preferred = str(self.config.get("controller.default_music_provider", "youtube") or "youtube").lower()
        if preferred.startswith("spot"):
            result = await self.search_spotify(clean_query)
            result["action"] = "play_music"
            result["provider"] = "spotify"
            return result
        result = await self.search_youtube(clean_query)
        result["action"] = "play_music"
        result["provider"] = "youtube"
        return result

    def _normalize_media_query(self, query: str) -> str:
        text = " ".join(str(query or "").strip().split())
        text = text.strip(" .?!")
        low = text.lower()
        if low in {"musica", "música", "som", "audio", "áudio"}:
            return "musica calma relaxante"
        if "musica calma" in low or "música calma" in low:
            return text
        return text


    async def download_github_project(self, query: str, destination: str | None = None) -> Dict[str, Any]:
        """Baixa um repositório público do GitHub como ZIP e extrai no Desktop ou destino informado."""
        self._ensure_enabled("network")
        self._assert_not_blacklisted("download_github_project", query, destination or "")
        self._ensure_enabled("files")
        clean_query = self._clean_github_query(query)
        if not clean_query:
            clean_query = "IA"

        dest_root = self._resolve_download_destination(destination)
        dest_root.mkdir(parents=True, exist_ok=True)

        repo = await self._github_find_repository(clean_query)
        full_name = repo.get("full_name") or "github_project"
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", full_name.replace("/", "_"))[:90]
        final_dir = dest_root / safe_name
        if final_dir.exists():
            stamp = time.strftime("%Y%m%d_%H%M%S")
            final_dir = dest_root / f"{safe_name}_{stamp}"

        zip_url = repo.get("zipball_url") or f"https://github.com/{full_name}/archive/refs/heads/main.zip"
        with tempfile.TemporaryDirectory(prefix="ai_github_") as tmp:
            zip_path = Path(tmp) / "repo.zip"
            req = urllib.request.Request(zip_url, headers={"User-Agent": "Ai-Hoshino-VTuberIA/1.0"})
            with urllib.request.urlopen(req, timeout=float(self.config.get("controller.github_download_timeout_seconds", 90))) as response:
                zip_path.write_bytes(response.read())
            extract_root = Path(tmp) / "extract"
            extract_root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_root)
            children = [p for p in extract_root.iterdir() if p.is_dir()]
            source_dir = children[0] if children else extract_root
            shutil.copytree(source_dir, final_dir)

        payload = {
            "ok": True,
            "action": "download_github_project",
            "query": clean_query,
            "repo": full_name,
            "url": repo.get("html_url") or f"https://github.com/{full_name}",
            "target": str(final_dir),
            "description": (repo.get("description") or "")[:300],
        }
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def generate_art(self, prompt: str, output_dir: str | None = None) -> Dict[str, Any]:
        """Gera arte usando SOMENTE modelos cloud de chat do Ollama.

        Importante: o Ollama Cloud listado no seletor do app expõe modelos LLM cloud
        (ex.: gemma4:31b-cloud, qwen3.5:cloud). O endpoint `/v1/images/generations`
        não existe nesse ambiente e os modelos `x/z-image-turbo`/`x/flux2-klein`
        são do recurso experimental `ollama run` local, então eles foram removidos
        daqui para obedecer à regra: não rodar nada no PC.

        Estratégia segura: pedir ao LLM cloud para criar uma arte vetorial SVG/HTML.
        O resultado é salvo como .svg + preview .html e pode ser enviado no Discord
        como arquivo, sem subprocess, sem GPU local e sem travar heartbeat.
        """
        self._ensure_enabled("files")
        self._ensure_enabled("network")
        self._assert_not_blacklisted("generate_art", prompt, output_dir or "")
        clean_prompt = " ".join(str(prompt or "").split()).strip()
        if not clean_prompt:
            raise RuntimeError("Prompt vazio para gerar arte.")

        dest = Path(output_dir or self.config.get("controller.art_output_dir", str(ROOT_DIR / "data" / "generated_art"))).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)

        # Somente modelos realmente disponíveis como cloud LLM no seletor do Ollama.
        models = [str(self.config.get("llm_image.generation_model", "gemma4:31b-cloud") or "gemma4:31b-cloud")]
        for fallback in self.config.get("llm_image.generation_fallback_models", ["qwen3.5:cloud", "kimi-k2.6:cloud", "glm-5.1:cloud"]) or []:
            fb = str(fallback or "").strip()
            if fb and fb not in models:
                models.append(fb)

        api_key_env = str(self.config.get("llm_image.api_key_env", "OLLAMA_API_KEY") or "OLLAMA_API_KEY")
        api_key = (self.config.env(api_key_env, "") if hasattr(self.config, "env") else os.environ.get(api_key_env, "")) or ""
        api_key = str(api_key).strip()
        if not api_key:
            raise RuntimeError(
                f"Ollama Cloud sem chave. Defina {api_key_env}=sua_api_key. "
                "Geração local está desativada de propósito."
            )

        cloud_base = str(self.config.get("llm_image.cloud_api_base", "https://ollama.com/api") or "https://ollama.com/api").rstrip("/")
        if cloud_base.endswith("/v1"):
            # Evita cair de novo em /v1/images/generations, que retornou 404 no seu log.
            cloud_base = cloud_base[:-3] + "/api"
        if not cloud_base.endswith("/api"):
            cloud_base = cloud_base + "/api"
        endpoint = f"{cloud_base}/chat"
        timeout = float(self.config.get("llm_image.generation_timeout_seconds", 180))

        last_error = ""
        for model in models:
            try:
                svg = await self._ollama_cloud_generate_svg_art(
                    endpoint=endpoint,
                    api_key=api_key,
                    model=model,
                    prompt=clean_prompt,
                    timeout=timeout,
                )
                stamp = time.strftime("%Y%m%d_%H%M%S")
                safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)[:40]
                target = dest / f"arte_{safe_model}_{stamp}.svg"
                html_target = dest / f"arte_{safe_model}_{stamp}_preview.html"
                png_target = dest / f"arte_{safe_model}_{stamp}.png"
                target.write_text(svg, encoding="utf-8")
                html_target.write_text(
                    "<!doctype html><meta charset='utf-8'><title>Aiko Arte</title>"
                    "<body style='margin:0;background:#111;display:grid;place-items:center;min-height:100vh'>"
                    + svg + "</body>",
                    encoding="utf-8",
                )
                png_ok = await self._render_svg_to_png(target, png_target)

                if bool(self.config.get("controller.open_generated_art", True)):
                    self._open_external_target(str(html_target))
                payload = {
                    "ok": True,
                    "action": "generate_art",
                    "provider": "ollama_cloud_chat_svg",
                    "endpoint": endpoint,
                    "model": model,
                    "target": str(target),
                    "preview": str(html_target),
                    "png": str(png_target) if png_ok else "",
                    "discord_file": str(png_target) if png_ok else str(target),
                    "attachments": [str(png_target)] if png_ok else [str(target)],
                    "prompt": clean_prompt,
                }
                await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
                return payload
            except Exception as exc:
                last_error = str(exc)
                continue
        raise RuntimeError(f"Falha ao gerar arte no Ollama Cloud por SVG. Último erro: {last_error}")


    async def _render_svg_to_png(self, svg_path: Path, png_path: Path) -> bool:
        """Converte a arte SVG para PNG para anexar direto no Discord.

        Não usa modelo local nem subprocess. Usa CairoSVG se estiver instalado;
        se não estiver, cria um PNG simples avisando que o SVG está disponível.
        """
        def _convert() -> bool:
            try:
                import cairosvg  # type: ignore
                cairosvg.svg2png(
                    url=str(svg_path),
                    write_to=str(png_path),
                    output_width=int(self.config.get("llm_image.png_width", 1024)),
                    output_height=int(self.config.get("llm_image.png_height", 1024)),
                )
                return png_path.exists() and png_path.stat().st_size > 0
            except Exception as exc:
                try:
                    from PIL import Image, ImageDraw  # type: ignore
                    img = Image.new("RGB", (1024, 1024), (18, 18, 24))
                    draw = ImageDraw.Draw(img)
                    msg = "Arte SVG gerada.\nFalha ao converter preview PNG.\nAbra o .svg ou instale cairosvg.\n" + str(exc)[:220]
                    draw.multiline_text((64, 64), msg, fill=(240, 240, 245), spacing=12)
                    img.save(png_path, "PNG")
                    return True
                except Exception:
                    return False
        return await asyncio.to_thread(_convert)

    async def _ollama_cloud_generate_svg_art(self, endpoint: str, api_key: str, model: str, prompt: str, timeout: float) -> str:
        """Usa /api/chat do Ollama Cloud com modelo LLM cloud para criar SVG.

        Isso não chama modelo local e não usa endpoint inexistente de imagem.
        """
        system = (
            "Você é um gerador de arte vetorial para uma IA VTuber. "
            "Responda somente JSON válido, sem markdown, no formato "
            "{\"svg\":\"<svg ...>...</svg>\"}. "
            "O SVG deve ser autocontido, bonito, 1024x1024, sem links externos, "
            "sem scripts, sem imagens base64 externas. Use gradientes, formas, texto curto se necessário."
        )
        user = (
            "Crie uma arte vetorial SVG baseada neste pedido. "
            "Se o pedido for 'baseada em você', imagine uma IA anime/vtuber chamada pelo host_ai_name, "
            "com estética digital, olhos expressivos, aura rosa/roxa/azul e detalhes tecnológicos.\n\n"
            f"Pedido: {prompt}"
        )

        def _request() -> str:
            payload = json.dumps({
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {
                    "temperature": float(self.config.get("llm_image.temperature", 0.55)),
                    "num_predict": int(self.config.get("llm_image.max_tokens", 3500)),
                },
            }).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "Aiko-VTuberIA/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
                body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
                raise RuntimeError(f"HTTP {getattr(exc, 'code', '?')} em {model}: {body[:800]}") from exc
            data = json.loads(body)
            content = str(((data.get("message") or {}).get("content") or data.get("response") or "")).strip()
            if not content:
                raise RuntimeError(f"Resposta vazia em {model}: {body[:800]}")
            parsed = self._extract_json_from_text(content)
            svg = str(parsed.get("svg") or "").strip() if isinstance(parsed, dict) else ""
            if not svg:
                # fallback: aceita SVG cru caso o modelo não respeite JSON
                m = re.search(r"<svg[\s\S]*?</svg>", content, flags=re.I)
                svg = m.group(0).strip() if m else ""
            if not svg.lower().startswith("<svg") or "</svg>" not in svg.lower():
                raise RuntimeError(f"Modelo {model} não devolveu SVG válido: {content[:600]}")
            if "<script" in svg.lower() or "javascript:" in svg.lower():
                raise RuntimeError("SVG bloqueado por conter script/javascript.")
            return svg
        return await asyncio.to_thread(_request)

    def _extract_json_from_text(self, text: str) -> Any:
        cleaned = str(text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
        try:
            return json.loads(cleaned)
        except Exception:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                return json.loads(cleaned[start:end + 1])
            raise

    async def pause_media(self) -> Dict[str, Any]:
        """Pausa/retoma mídia ativa usando tecla multimídia, com fallback para espaço."""
        self._ensure_enabled("system_keys")
        pyautogui = self._import_pyautogui()
        method = "playpause"
        try:
            pyautogui.press("playpause")
        except Exception:
            method = "space"
            pyautogui.press("space")
        payload = {"ok": True, "action": "pause_media", "method": method}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def media_next(self) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        pyautogui = self._import_pyautogui()
        pyautogui.press("nexttrack")
        payload = {"ok": True, "action": "media_next"}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def media_previous(self) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        pyautogui = self._import_pyautogui()
        pyautogui.press("prevtrack")
        payload = {"ok": True, "action": "media_previous"}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    def _resolve_download_destination(self, destination: str | None = None) -> Path:
        text = str(destination or "").strip().strip('"')
        normalized = text.lower()
        if not text or normalized in {"desktop", "area de trabalho", "área de trabalho", "mesa"}:
            return Path.home() / "Desktop"
        if normalized in {"downloads", "download"}:
            return Path.home() / "Downloads"
        return self._resolve_allowed_file_path(text, must_exist=False)

    def _clean_github_query(self, query: str) -> str:
        text = " ".join(str(query or "").split()).strip(" .?!")
        text = re.sub(r"(?i)\b(baixe|baixar|baixa|download|github|repositorio|reposit[oó]rio|projeto|qualquer|pode|colocar|coloque|colcoar|colcoque|do|da|no|na|em|desktop|area de trabalho|área de trabalho|mesmo)\b", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text or "IA"

    async def _github_find_repository(self, query: str) -> Dict[str, Any]:
        # Primeiro tenta uma busca mais específica em repositórios públicos.
        search_url = "https://api.github.com/search/repositories?q=" + quote_plus(query) + "&sort=stars&order=desc&per_page=5"
        req = urllib.request.Request(search_url, headers={"User-Agent": "Ai-Hoshino-VTuberIA/1.0", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=float(self.config.get("controller.github_search_timeout_seconds", 25))) as response:
            data = json.loads(response.read().decode("utf-8", errors="replace"))
        items = data.get("items") or []
        if not items:
            raise RuntimeError(f"Nao encontrei repositorio publico no GitHub para: {query}")
        return items[0]

    async def open_application(self, app_name: str) -> Dict[str, Any]:
        self._ensure_enabled("applications")
        app_key = self._normalize_app_key(app_name)
        site_targets = {
            "youtube": "https://www.youtube.com",
            "yt": "https://www.youtube.com",
            "youtube music": "https://music.youtube.com",
            "google": "https://www.google.com",
            "gmail": "https://mail.google.com",
            "spotify_web": "https://open.spotify.com",
            "vscode": "vscode", "visual studio code": "vscode",
        }
        if app_key in site_targets:
            result = await self.open_url(site_targets[app_key])
            result["action"] = "open_application"
            result["target"] = app_key
            return result

        attempts = self._resolve_app_commands(app_key)
        errors: list[str] = []
        for command in attempts:
            try:
                if self._launch_command(command):
                    payload = {"ok": True, "action": "open_application", "target": app_key, "command": command}
                    await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
                    return payload
            except Exception as exc:
                errors.append(f"{command!r}: {exc}")
        details = "; ".join(errors[-3:]) if errors else "sem rota encontrada"
        raise RuntimeError(f"Aplicativo nao abriu ou nao foi encontrado: {app_name}. Detalhe: {details}")

    async def open_path(self, raw_path: str) -> Dict[str, Any]:
        self._ensure_enabled("files")
        target = Path(raw_path).expanduser().resolve()
        if not target.exists():
            raise RuntimeError(f"Caminho nao encontrado: {target}")
        if not self._open_external_target(str(target)):
            raise RuntimeError(f"Nao consegui abrir o caminho: {target}")
        payload = {"ok": True, "action": "open_path", "target": str(target)}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload


    async def read_file(self, raw_path: str, max_chars: int = 12000) -> Dict[str, Any]:
        self._ensure_enabled("files")
        target = self._resolve_allowed_file_path(raw_path, must_exist=True)
        text = target.read_text(encoding="utf-8", errors="replace")[:max_chars]
        payload = {"ok": True, "action": "read_file", "target": str(target), "text": text}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, {k: v for k, v in payload.items() if k != "text"})
        return payload

    async def write_file(self, raw_path: str, content: str, append: bool = False, create_backup: bool = True) -> Dict[str, Any]:
        self._ensure_enabled("files")
        target = self._resolve_allowed_file_path(raw_path, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if create_backup and target.exists() and not append:
            backup = target.with_suffix(target.suffix + ".bak")
            shutil.copy2(target, backup)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8", errors="replace") as fh:
            fh.write(str(content or ""))
        payload = {"ok": True, "action": "write_file", "target": str(target), "append": append, "backup": str(backup) if backup else ""}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def replace_in_file(self, raw_path: str, old: str, new: str, create_backup: bool = True) -> Dict[str, Any]:
        self._ensure_enabled("files")
        target = self._resolve_allowed_file_path(raw_path, must_exist=True)
        text = target.read_text(encoding="utf-8", errors="replace")
        if old not in text:
            raise RuntimeError("Texto antigo nao encontrado no arquivo.")
        backup = None
        if create_backup:
            backup = target.with_suffix(target.suffix + ".bak")
            shutil.copy2(target, backup)
        count = text.count(old)
        target.write_text(text.replace(old, new), encoding="utf-8", errors="replace")
        payload = {"ok": True, "action": "replace_in_file", "target": str(target), "count": count, "backup": str(backup) if backup else ""}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def list_files(self, raw_path: str, pattern: str = "*", limit: int = 80) -> Dict[str, Any]:
        self._ensure_enabled("files")
        root = self._resolve_allowed_file_path(raw_path, must_exist=True)
        if not root.is_dir():
            root = root.parent
        items = []
        for child in root.iterdir():
            if fnmatch.fnmatch(child.name, pattern):
                items.append(str(child))
            if len(items) >= limit:
                break
        payload = {"ok": True, "action": "list_files", "target": str(root), "items": items}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, {"ok": True, "action": "list_files", "target": str(root), "count": len(items)})
        return payload

    async def type_text(self, text: str, interval: float | None = None) -> Dict[str, Any]:
        """Digita texto na janela ativa usando automação local."""
        self._ensure_enabled("system_keys")
        self._assert_not_blacklisted("type_text", text)
        value = str(text or "")
        if not value:
            raise RuntimeError("Texto vazio para digitar.")
        pyautogui = self._import_pyautogui()
        used = "clipboard"
        try:
            import pyperclip  # type: ignore
            pyperclip.copy(value)
            time.sleep(float(self.config.get("controller.typing_focus_delay_seconds", 0.25)))
            pyautogui.hotkey("ctrl", "v")
        except Exception:
            used = "write"
            pyautogui.write(value, interval=float(interval if interval is not None else self.config.get("controller.typing_interval_seconds", 0.01)))
        payload = {"ok": True, "action": "type_text", "chars": len(value), "method": used}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def press_key(self, key: str, presses: int = 1) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        self._assert_not_blacklisted("press_key", key)
        clean_key = str(key or "").strip().lower()
        if not clean_key:
            raise RuntimeError("Tecla vazia.")
        amount = max(1, int(presses))
        pyautogui = self._import_pyautogui()
        pyautogui.press(clean_key, presses=amount)
        payload = {"ok": True, "action": "press_key", "key": clean_key, "presses": amount}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def hotkey(self, *keys: str) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        self._assert_not_blacklisted("hotkey", "+".join(keys))
        clean_keys = [str(k or "").strip().lower() for k in keys if str(k or "").strip()]
        if not clean_keys:
            raise RuntimeError("Hotkey vazia.")
        pyautogui = self._import_pyautogui()
        pyautogui.hotkey(*clean_keys)
        payload = {"ok": True, "action": "hotkey", "keys": clean_keys}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def erase_text(self, chars: int = 1) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        amount = max(1, int(chars or 1))
        pyautogui = self._import_pyautogui()
        pyautogui.press("backspace", presses=amount)
        payload = {"ok": True, "action": "erase_text", "chars": amount}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    async def read_clipboard(self) -> Dict[str, Any]:
        self._ensure_enabled("system_keys")
        try:
            import pyperclip  # type: ignore
            text = str(pyperclip.paste() or "")
        except Exception as exc:
            raise RuntimeError(f"Nao consegui ler a area de transferencia: {exc}") from exc
        payload = {"ok": True, "action": "read_clipboard", "text": text}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, {"ok": True, "action": "read_clipboard", "chars": len(text)})
        return payload

    async def open_application_and_type(self, app_name: str, text: str, delay_seconds: float | None = None) -> Dict[str, Any]:
        app_result = await self.open_application(app_name)
        time.sleep(float(delay_seconds if delay_seconds is not None else self.config.get("controller.app_type_delay_seconds", 1.0)))
        type_result = await self.type_text(text)
        payload = {"ok": True, "action": "open_application_and_type", "target": app_result.get("target"), "chars": type_result.get("chars", 0)}
        await self.event_bus.publish(EVENT_CONTROLLER_ACTION, payload)
        return payload

    def _import_pyautogui(self):
        try:
            import pyautogui  # type: ignore
        except Exception as exc:
            raise RuntimeError("pyautogui nao esta instalado. Rode: pip install pyautogui pyperclip") from exc
        try:
            pyautogui.PAUSE = float(self.config.get("controller.pyautogui_pause_seconds", 0.04))
            pyautogui.FAILSAFE = bool(self.config.get("controller.pyautogui_failsafe", True))
        except Exception:
            pass
        return pyautogui

    def _resolve_allowed_file_path(self, raw_path: str, must_exist: bool = False) -> Path:
        self._assert_not_blacklisted("file_path", raw_path)
        text = str(raw_path or "").strip().strip('"')
        if not text:
            raise RuntimeError("Caminho vazio.")
        target = Path(text).expanduser().resolve()
        if must_exist and not target.exists():
            raise RuntimeError(f"Caminho nao encontrado: {target}")
        low = str(target).lower()
        sensitive_names = ("windows\\system32", "windows/system32", "\\.ssh", "/.ssh", "startup")
        if any(name in low for name in sensitive_names):
            raise RuntimeError("Caminho sensivel bloqueado para protecao do sistema.")
        return target

    def _normalize_url(self, url: str) -> str:
        value = str(url or "").strip()
        if not value:
            return "https://www.google.com"
        if value.startswith(("http://", "https://", "file://")):
            return value
        if "." in value and " " not in value:
            return f"https://{value}"
        return value

    def _open_external_target(self, target: str) -> bool:
        self._assert_not_blacklisted("open_external_target", target)
        target = str(target or "").strip()
        if not target:
            return False
        system = platform.system().lower()
        try:
            if system == "windows":
                os.startfile(target)  # type: ignore[attr-defined]
                return True
            if system == "darwin":
                subprocess.Popen(["open", target])
                return True
            opener = shutil.which("xdg-open")
            if opener:
                subprocess.Popen([opener, target])
                return True
        except Exception:
            pass
        try:
            return bool(webbrowser.open(target, new=2, autoraise=True))
        except Exception:
            return False

    def _ensure_enabled(self, permission_name: str) -> None:
        if not self.enabled or not getattr(self.state, "controller_enabled", True):
            raise RuntimeError("Controller esta desativado.")
        if not self.permissions().get(permission_name, False):
            raise RuntimeError(f"Permissao negada para: {permission_name}")

    def _normalize_app_key(self, app_name: str) -> str:
        name = " ".join(str(app_name or "").strip().lower().split())
        aliases = {
            "navegador": "browser", "browser": "browser", "google chrome": "chrome", "chrome": "chrome",
            "microsoft edge": "edge", "edge": "edge", "explorador": "explorer", "arquivos": "explorer",
            "arquivo": "explorer", "bloco de notas": "notepad", "notas": "notepad", "notepad": "notepad",
            "calculadora": "calculator", "calc": "calculator", "calculator": "calculator", "yt": "youtube",
            "spoty": "spotify", "spoti": "spotify", "spotify web": "spotify_web", "youtube music": "youtube music",
            "musica": "spotify", "música": "spotify", "vscode": "vscode", "vs code": "vscode", "visual studio code": "vscode", "photoshop": "photoshop", "premiere": "premiere", "premiere pro": "premiere", "capcut": "capcut", "audacity": "audacity", "obs": "obs", "vlc": "vlc",
        }
        return aliases.get(name, name)

    def _launch_command(self, command: Any) -> bool:
        self._assert_not_blacklisted("launch_command", command)
        if not command:
            return False
        if isinstance(command, str):
            if command.startswith("url:"):
                return self._open_external_target(command[4:])
            if command.startswith("startfile:"):
                os.startfile(command.split(":", 1)[1])  # type: ignore[attr-defined]
                return True
            subprocess.Popen(command, shell=True)
            return True
        if isinstance(command, (list, tuple)):
            subprocess.Popen(list(command), shell=False)
            return True
        return False

    def _resolve_app_commands(self, app_key: str) -> List[Any]:
        mapped = self.config.get(f"controller.app_map.{app_key}")
        attempts: List[Any] = [mapped] if mapped else []
        if app_key == "browser":
            return attempts + ["url:" + self.config.get("controller.default_browser_url", "https://www.google.com")]
        system = platform.system().lower()
        if system == "windows":
            attempts.extend(self._windows_app_commands(app_key))
        elif system == "darwin":
            attempts.extend(self._mac_app_commands(app_key))
        else:
            attempts.extend(self._linux_app_commands(app_key))
        return attempts

    def _windows_app_commands(self, app_key: str) -> List[Any]:
        exe_aliases = {
            "chrome": ["chrome.exe", "chrome"], "edge": ["msedge.exe", "msedge"], "opera": ["opera.exe", "opera"],
            "firefox": ["firefox.exe", "firefox"], "explorer": ["explorer.exe"], "notepad": ["notepad.exe"],
            "calculator": ["calc.exe", "calculator:"], "discord": ["Discord.exe", "discord.exe", "discord"],
            "spotify": ["Spotify.exe", "spotify.exe", "spotify"], "steam": ["steam.exe", "steam"], "vscode": ["Code.exe", "code"], "photoshop": ["Photoshop.exe", "photoshop"], "premiere": ["Adobe Premiere Pro.exe", "premiere"], "capcut": ["CapCut.exe", "capcut"], "audacity": ["Audacity.exe", "audacity"], "obs": ["obs64.exe", "obs"], "vlc": ["vlc.exe", "vlc"],
        }
        app_names = {
            "chrome": ["Google Chrome"], "edge": ["Microsoft Edge"], "opera": ["Opera"], "firefox": ["Mozilla Firefox", "Firefox"],
            "discord": ["Discord"], "spotify": ["Spotify"], "steam": ["Steam"], "notepad": ["Notepad"], "calculator": ["Calculator", "Calculadora"],
        }
        attempts: List[Any] = []
        for exe in exe_aliases.get(app_key, [app_key]):
            if exe.endswith(":"):
                attempts.append(f"startfile:{exe}")
            else:
                attempts.append(["cmd", "/c", "start", "", exe])
                attempts.append(["powershell", "-NoProfile", "-Command", f"Start-Process {exe!r}"])
        attempts.extend(self._known_windows_paths(app_key))
        attempts.extend(self._start_menu_shortcuts(app_names.get(app_key, [app_key])))
        return attempts

    def _known_windows_paths(self, app_key: str) -> List[str]:
        env = os.environ
        roots = [env.get("ProgramFiles", ""), env.get("ProgramFiles(x86)", ""), env.get("LOCALAPPDATA", ""), env.get("APPDATA", "")]
        relative = {
            "chrome": [r"Google\Chrome\Application\chrome.exe"], "edge": [r"Microsoft\Edge\Application\msedge.exe"],
            "opera": [r"Programs\Opera\opera.exe", r"Opera Software\Opera Stable\opera.exe"], "firefox": [r"Mozilla Firefox\firefox.exe"],
            "discord": [r"Discord\Update.exe --processStart Discord.exe", r"Discord\app-*\Discord.exe"],
            "spotify": [r"Spotify\Spotify.exe"], "steam": [r"Steam\steam.exe"], "vscode": [r"Programs\Microsoft VS Code\Code.exe"], "capcut": [r"Programs\CapCut\CapCut.exe"], "audacity": [r"Audacity\Audacity.exe"], "vlc": [r"VideoLAN\VLC\vlc.exe"],
        }
        attempts: List[str] = []
        for root in [x for x in roots if x]:
            for rel in relative.get(app_key, []):
                candidate = Path(root) / rel
                if "*" in str(candidate):
                    for match in candidate.parent.glob(candidate.name):
                        if match.exists():
                            attempts.append(f'"{match}"')
                elif candidate.exists():
                    attempts.append(f'"{candidate}"')
        return attempts

    def _start_menu_shortcuts(self, names: Iterable[str]) -> List[str]:
        if not sys.platform.startswith("win"):
            return []
        roots = [
            Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
            Path(os.environ.get("ProgramData", "")) / r"Microsoft\Windows\Start Menu\Programs",
        ]
        lowered_names = [str(x).lower() for x in names]
        attempts: List[str] = []
        for root in roots:
            if not root.exists():
                continue
            for link in root.rglob("*.lnk"):
                lname = link.stem.lower()
                if any(token in lname for token in lowered_names):
                    attempts.append(f"startfile:{link}")
        return attempts

    def _mac_app_commands(self, app_key: str) -> List[Any]:
        apps = {"chrome": "Google Chrome", "edge": "Microsoft Edge", "opera": "Opera", "firefox": "Firefox", "notepad": "TextEdit", "calculator": "Calculator", "discord": "Discord", "spotify": "Spotify", "steam": "Steam", "vscode": "Visual Studio Code", "photoshop": "Adobe Photoshop", "premiere": "Adobe Premiere Pro", "capcut": "CapCut", "audacity": "Audacity", "obs": "OBS", "vlc": "VLC", "explorer": str(Path.home())}
        app = apps.get(app_key, app_key)
        return [["open", app]] if app_key == "explorer" else [["open", "-a", app]]

    def _linux_app_commands(self, app_key: str) -> List[Any]:
        defaults = {"chrome": ["google-chrome"], "edge": ["microsoft-edge"], "opera": ["opera"], "firefox": ["firefox"], "notepad": ["gedit"], "calculator": ["gnome-calculator"], "discord": ["discord"], "spotify": ["spotify"], "steam": ["steam"], "vscode": ["code"], "photoshop": ["photoshop"], "premiere": ["premiere"], "capcut": ["capcut"], "audacity": ["audacity"], "obs": ["obs"], "vlc": ["vlc"], "explorer": [shutil.which("xdg-open") or "xdg-open", str(Path.home())]}
        return [defaults.get(app_key, [app_key])]
