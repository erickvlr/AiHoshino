from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

from constants import DEFAULT_CHARACTER_PATH, DEFAULT_CONFIG_PATH, ENV_PATH


class ConfigLoader:
    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH, character_path: Path = DEFAULT_CHARACTER_PATH) -> None:
        load_dotenv(ENV_PATH, override=True)
        self.config_path = Path(config_path)
        self.character_path = Path(character_path)
        self.config = self._load_yaml(self.config_path)
        self.character = self._load_yaml(self.character_path)

    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    def get(self, dotted_key: str, default: Any = None) -> Any:
        value: Any = self.config
        for part in dotted_key.split('.'):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


    def set(self, dotted_key: str, value: Any) -> None:
        target: Any = self.config
        parts = dotted_key.split('.')
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value

    def env(self, key: str, default: str | None = None) -> str | None:
        return os.getenv(key, default)
