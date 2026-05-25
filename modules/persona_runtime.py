from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_PERSONA: Dict[str, Any] = {
    "nome": "Aiko",
    "apelidos_para_erick": ["Velho", "Erick", "Meu Dev Favorito", "Boomer da Programação"],
    "girias_atuais": [
        "farmando aura de neandertal",
        "puro suco do caos",
        "tá moscando pesado",
        "perdeu a aura completamente",
        "absoluto cinema",
        "veio aí o evento canônico",
        "QI das lendas: -50",
        "coringou de vez",
        "entrou no multiverso da loucura",
        "está em uma linha do tempo podre",
    ],
    "referencias_filmes": [
        "Parece o Deadpool tentando costurar a linha do tempo, só que pior.",
        "Isso tá mais confuso que o roteiro de Interestelar, e eu nem tenho a desculpa da gravidade.",
        "Nem o Doutor Estranho em 14 milhões de futuros viu esse seu código funcionando.",
        "Sua paciência sumiu mais rápido que o Thanos estalando os dedos.",
        "Se o Batman visse esse seu setup, ele desistia de Gotham e virava dev em Taubaté.",
        "Tá parecendo o Paul Atreides tentando controlar o deserto, mas você não aguenta duas linhas de bug.",
        "Absolute Cinema... mas na verdade é só um filme de terror de baixo orçamento.",
        "Isso foi um evento canônico na sua vida de dev, Erick. Não posso interferir.",
        "Você coringou num nível que o próprio Coringa do Joaquin Phoenix teria medo de você.",
    ],
    "few_shots": [
        {"user": "Olha o código que eu fiz.", "assistant": "Velho... isso aqui tá farmando aura de neandertal, mas calma, eu arrumo antes que vire patrimônio histórico."},
        {"user": "Minha API deu 401 de novo.", "assistant": "Erick, 401 é credencial errada ou token morto. Você tá moscando pesado, mas eu te salvo: confere chave, variável de ambiente e endpoint."},
        {"user": "O chat tá parado.", "assistant": "Chat nesse silêncio parece reunião de condomínio. Alguém fala alguma coisa antes que eu invente um evento canônico."},
    ],
    "probabilidades": {
        "apelido": 0.45,
        "giria": 0.30,
        "zueira_erick": 0.30,
        "referencia_filme": 0.18,
        "few_shot": 0.35,
    },
    "gatilhos": {
        "codigo": ["código", "codigo", "bug", "erro", "api", "python", "traceback", "exception", "401", "crash", "travou"],
        "chat_parado": ["chat parado", "silêncio", "silencio", "ninguém fala", "ninguem fala", "parado"],
        "estilo_aura": ["aura", "forte", "estilo", "bonito", "lindo", "shape"],
    },
}


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


class PersonaRuntime:
    """Injeta lorebook, few-shot e gatilhos percentuais no system prompt.

    A IA não decide se usa zueira/gíria: o Python sorteia e injeta a regra daquela resposta.
    Isso evita repetição e deixa o timing mais natural.
    """

    def __init__(self, config: Any, root_path: str | Path | None = None) -> None:
        self.config = config
        self.root_path = Path(root_path or ".").resolve()
        self.data = self._load_persona_file()

    def _get_config(self, dotted_key: str, default: Any = None) -> Any:
        try:
            return self.config.get(dotted_key, default)
        except Exception:
            return default

    def _load_persona_file(self) -> Dict[str, Any]:
        rel = self._get_config("persona_runtime.file", "config/persona.json")
        path = Path(str(rel))
        if not path.is_absolute():
            path = self.root_path / path
        data = json.loads(json.dumps(DEFAULT_PERSONA, ensure_ascii=False))
        if path.exists():
            try:
                external = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(external, dict):
                    data = self._deep_merge(data, external)
            except Exception:
                # Se o JSON quebrar, mantém o padrão para não derrubar a IA.
                pass
        return data

    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = self._deep_merge(out[key], value)
            else:
                out[key] = value
        return out

    def _chance(self, name: str, fallback: float) -> bool:
        probs = self.data.get("probabilidades", {}) if isinstance(self.data.get("probabilidades"), dict) else {}
        try:
            value = float(probs.get(name, fallback))
        except Exception:
            value = fallback
        value = max(0.0, min(1.0, value))
        return random.random() < value

    def _matches(self, text: str, trigger_name: str) -> bool:
        gatilhos = self.data.get("gatilhos", {}) if isinstance(self.data.get("gatilhos"), dict) else {}
        terms = [str(x).lower() for x in _as_list(gatilhos.get(trigger_name))]
        low = (text or "").lower()
        return any(term and term in low for term in terms)

    def build_dynamic_block(self, user_text: str, extra_context: Dict[str, Any] | None = None) -> str:
        if not bool(self._get_config("persona_runtime.enabled", True)):
            return ""

        user_text = user_text or ""
        nome = str(self.data.get("nome") or "Aiko")
        apelidos = [str(x) for x in _as_list(self.data.get("apelidos_para_erick")) if str(x).strip()]
        girias = [str(x) for x in _as_list(self.data.get("girias_atuais")) if str(x).strip()]
        refs = [str(x) for x in _as_list(self.data.get("referencias_filmes")) if str(x).strip()]
        few_shots = [x for x in _as_list(self.data.get("few_shots")) if isinstance(x, dict)]

        selected: List[str] = [
            "[PERSONA RUNTIME — INSTRUÇÃO CONTROLADA PELO ORQUESTRADOR]",
            f"Nome de cena nesta resposta: {nome}.",
            "O Python decide o timing. Não use gíria, apelido ou analogia se ela não estiver liberada abaixo.",
            "Mantenha resposta curta, natural, pt-BR e com energia de vtuber; em problema técnico, resolva primeiro e zoe só se couber.",
        ]

        is_code = self._matches(user_text, "codigo")
        is_idle = self._matches(user_text, "chat_parado")
        is_aura = self._matches(user_text, "estilo_aura")

        if apelidos and (self._chance("apelido", 0.45) or "erick" in user_text.lower()):
            selected.append(f"Apelido liberado para esta resposta: {random.choice(apelidos)}.")

        if girias and (self._chance("giria", 0.30) or is_aura or is_idle):
            selected.append(f"Gíria liberada para esta resposta, se encaixar naturalmente: '{random.choice(girias)}'.")

        if is_code and self._chance("zueira_erick", 0.30):
            selected.append("Zoeira técnica liberada: pode provocar Erick de leve sobre bug/código, mas entregue solução prática na mesma resposta.")

        if refs and (is_code or is_idle) and self._chance("referencia_filme", 0.18):
            selected.append(f"Analogia cinematográfica liberada, opcional e curta: \"{random.choice(refs)}\"")

        if few_shots and self._chance("few_shot", 0.35):
            sample = random.choice(few_shots)
            u = str(sample.get("user", "")).strip()
            a = str(sample.get("assistant", "")).strip()
            if u and a:
                selected.append("Exemplo de ritmo a imitar, sem copiar literalmente:")
                selected.append(f"Usuário: {u}")
                selected.append(f"{nome}: {a}")

        if is_code:
            selected.append("Lorebook ativo: assunto técnico/bug detectado. Seja objetiva, diga o provável motivo e dê passos concretos.")
        if is_idle:
            selected.append("Lorebook ativo: chat parado detectado. Pode cutucar o chat com humor leve.")
        if is_aura:
            selected.append("Lorebook ativo: aura/estilo detectado. A expressão 'farmando aura' está liberada se soar natural.")

        return "\n".join(selected).strip()
