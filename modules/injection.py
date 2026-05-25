from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(order=True)
class Injection:
    priority: int
    key: str
    text: str
    enabled: bool = True


class InjectionRegistry:
    def __init__(self, max_items: int = 18) -> None:
        self.max_items = max_items
        self._items: Dict[str, Injection] = {}

    def upsert(self, key: str, text: str, priority: int, enabled: bool = True) -> None:
        self._items[key] = Injection(priority=priority, key=key, text=text.strip(), enabled=enabled)

    def remove(self, key: str) -> None:
        self._items.pop(key, None)

    def render(self) -> str:
        active = [item for item in self._items.values() if item.enabled and item.text.strip()]
        # Mantem as injeções MAIS importantes quando passar do limite.
        # Antes, sorted(active) pegava as menores prioridades e podia cortar
        # focus.mode/custom.rules/ai_middleware, justamente as instruções dinâmicas.
        selected = sorted(active, key=lambda item: item.priority, reverse=True)[: self.max_items]
        selected = sorted(selected, key=lambda item: item.priority)
        return "\n\n".join(item.text for item in selected).strip()
