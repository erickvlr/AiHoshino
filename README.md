# Projeto Vtuber IA — Ai Hoshino / Aiko

Este projeto é uma IA Vtuber em Python inspirada em assistentes estilo Neuro-sama, com foco em conversa em tempo real, voz, memória, Discord, Twitch, visão de tela, automação local e integração com VTube Studio.

A aplicação funciona como um “cérebro” central: ela recebe mensagens do console, microfone, Discord ou Twitch, monta contexto com persona/memória/plugins, chama um modelo de linguagem via Ollama, gera resposta, fala com TTS e pode acionar avatar, comandos, visão, memória e automações.

> **Aviso importante:** este projeto executa automações locais, conecta bots, usa tokens de API e pode responder publicamente em Discord/Twitch. Configure com cuidado, teste primeiro em ambiente privado e nunca publique seu `.env` com tokens reais.

---

## Features

- IA conversacional em português brasileiro com persona customizável.
- LLM principal via Ollama/API compatível.
- STT com Deepgram para reconhecimento de fala em tempo real.
- TTS com suporte a Cartesia, ElevenLabs, Pocket TTS e GPT-SoVITS.
- Integração com Discord para texto, DM, voz, comandos e leitura de arquivos.
- Integração com Twitch IRC para ler/responder chat.
- Memória de longo prazo com ChromaDB e embeddings via Ollama.
- Persona dinâmica com gírias, apelidos, few-shots e probabilidade de estilo.
- Visão de tela/imagem com captura, OCR e modelo multimodal.
- Controle de VTube Studio via WebSocket, hotkeys, emotes e parâmetros.
- Controller local com PyAutoGUI para abrir navegador, URLs, apps, digitar e executar ações permitidas.
- Moderação e blacklist antes de enviar texto ao LLM.
- Sistema de plugins/injections para adicionar contexto e comandos.
- Autonomia/proatividade com cooldowns, paciência, modo social e governador de segurança.
- Monitor de segurança com logs em `data/logs`.
- Suporte opcional a bridge HTTP local com token para integração externa.

---

## Estrutura do projeto

```txt
projetoVtuberIA/
├─ app/
│  ├─ application.py          # Loop principal, console, hotkeys, visão e lifecycle
│  ├─ bootstrap.py            # Monta todos os serviços/módulos/plugins
│  ├─ config_loader.py        # Carrega config.yaml, .env e acessos por chave
│  ├─ event_bus.py            # Barramento de eventos interno
│  └─ state.py                # Estado global da aplicação
│
├─ config/
│  ├─ config.yaml             # Configuração principal do projeto
│  ├─ character.yaml          # Identidade, personalidade, lore e regras da Ai
│  └─ persona.json            # Gírias, apelidos, few-shots e probabilidades
│
├─ data/
│  ├─ cache/                  # Cache de dispositivos, token VTube Studio, emoção etc.
│  ├─ logs/                   # Logs de segurança/autonomia/requests
│  ├─ memory/                 # Memória textual e banco ChromaDB
│  ├─ discord_file_inbox/     # Arquivos recebidos pelo Discord
│  ├─ discord_image_inbox/    # Imagens recebidas pelo Discord
│  └─ generated_art/          # Artes/imagens geradas
│
├─ llms/
│  ├─ base.py                 # Cliente base compatível com API tipo OpenAI/Ollama
│  ├─ llmtext.py              # Respostas de texto
│  └─ llmimagem.py            # Visão/análise/geração visual via LLM
│
├─ modules/
│  ├─ orchestrator.py         # Núcleo que recebe turnos e decide o fluxo
│  ├─ memory.py               # Memória, RAG, ChromaDB e fatos
│  ├─ plugin_manager.py       # Carrega plugins
│  ├─ custom_prompt.py        # Prompt/persona/injections
│  ├─ persona_runtime.py      # Aplica gírias/apelidos/few-shots dinâmicos
│  ├─ mcp_manager.py          # Ferramentas MCP
│  └─ behavior_governor.py    # Controla tamanho/tom/repetição
│
├─ plugins/
│  ├─ core_commands_plugin.py
│  ├─ controller_plugin.py
│  ├─ mood_plugin.py
│  ├─ clock_plugin.py
│  ├─ content_moderation_plugin.py
│  ├─ ai_middleware_plugin.py
│  ├─ diana_middleware_plugin.py
│  └─ admin_control_plugin.py
│
├─ services/
│  ├─ stt.py                  # Reconhecimento de fala
│  ├─ tts.py                  # TTS local/Pocket/GPT-SoVITS
│  ├─ tts2.py                 # TTS2 com Cartesia/ElevenLabs
│  ├─ discord_chat.py         # Bot Discord texto/voz/arquivos
│  ├─ twitch_chat.py          # Twitch IRC
│  ├─ controller.py           # Automação local segura
│  ├─ audio_devices.py        # Descoberta de microfone/saída
│  ├─ vtube_studio.py         # VTube Studio WebSocket
│  ├─ web_research.py         # Pesquisa web
│  ├─ autonomy_engine.py      # Proatividade/autonomia
│  └─ security_monitor.py     # Logs e alertas de segurança
│
├─ tools/
│  ├─ listar_audio.py         # Lista dispositivos de áudio
│  ├─ test_audio.py           # Testa microfone
│  └─ capture_screen.py       # Captura tela
│
├─ voice/
│  └─ aiko.wav                # Áudio de referência para voz local
│
├─ .env                       # Tokens e variáveis de ambiente
├─ black.list                 # Termos/comandos bloqueados
├─ constants.py               # Constantes globais e caminhos
├─ main.py                    # Entrada principal
├─ orchestrator.py            # Arquivo grande legado/auxiliar
├─ requirements_full.txt      # Dependências Python
└─ start_ai_hoshino_python_bridge.bat
```

---

## Arquitetura

### Fluxo principal

1. `main.py` inicia o loop assíncrono.
2. `app/bootstrap.py` cria config, estado global, event bus, LLMs, memória, STT, TTS, Discord, Twitch, VTube Studio, controller e plugins.
3. `app/application.py` inicia os serviços.
4. A entrada do usuário chega pelo console, microfone, Discord ou Twitch.
5. O `OrchestratorModule` recebe o turno.
6. O projeto aplica:
   - anti-repetição;
   - moderação;
   - persona;
   - memória/RAG;
   - contexto de plugins;
   - modo de baixa latência quando aplicável;
   - visão, controller ou comandos, se necessário.
7. `llms/llmtext.py` chama o modelo de texto.
8. A resposta é enviada para:
   - console;
   - TTS;
   - Discord/Twitch;
   - VTube Studio;
   - memória, se configurado.
9. Serviços de autonomia/paciência podem gerar falas proativas com limites de segurança.

---

## Requisitos

### Sistema recomendado

- Windows 10/11.
- Python 3.11 ou superior.
- Git instalado.
- FFmpeg instalado no PATH, principalmente para voz no Discord.
- Microfone real para STT.
- Dispositivo de áudio virtual para separar voz da IA do microfone.
- VTube Studio instalado, se quiser avatar.
- OBS, se quiser streamar.
- Conexão estável com internet para APIs cloud.

### Hardware

Depende do LLM/TTS usado.

Para usar APIs cloud como Ollama Cloud, Cartesia, ElevenLabs e Deepgram:

- CPU comum já funciona.
- 8 GB RAM ou mais.
- GPU não é obrigatória.

Para rodar modelos locais pesados:

- 16 GB RAM ou mais recomendado.
- GPU NVIDIA com VRAM suficiente, se usar LLM/TTS local.
- Quanto maior o modelo, maior o consumo.

### Dependências externas

Você pode precisar instalar/configurar:

- [Python](https://www.python.org/)
- [Ollama](https://ollama.com/)
- [FFmpeg](https://ffmpeg.org/)
- [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) ou alternativa
- [VTube Studio](https://denchisoft.com/) via Steam
- Tesseract OCR, se for usar OCR local
- Conta/API Deepgram para STT
- Conta/API Cartesia ou ElevenLabs para TTS cloud
- Bot Discord criado no Discord Developer Portal
- Token OAuth da Twitch, se for usar Twitch

---

## Tokens e chaves necessários

O projeto lê tokens principalmente pelo arquivo `.env`.

### Obrigatórios conforme recursos ligados

| Recurso | Variável | Obrigatório quando |
|---|---|---|
| LLM Ollama Cloud/API | `OLLAMA_API_KEY` | Usar modelos cloud ou endpoint protegido |
| Ollama local/API | `OLLAMA_BASE_URL` | Sempre que usar Ollama/API compatível |
| STT Deepgram | `DEEPGRAM_API_KEY` | `stt.provider: deepgram` |
| Discord | `DISCORD_TOKEN` | `discord.enabled: true` |
| Twitch | `TWITCH_OAUTH` | `twitch.enabled: true` |
| Cartesia TTS | `CARTESIA_API_KEY` | TTS2 com `engine: cartesia` |
| Cartesia Voice | `CARTESIA_VOICE_ID` | Usar voz específica da Cartesia |
| ElevenLabs | `ELEVENLABS_API_KEY` | TTS2 com ElevenLabs |
| ElevenLabs Voice | `ELEVENLABS_VOICE_ID` | Usar voz específica da ElevenLabs |
| Bridge local | `AI_BRIDGE_TOKEN` | `security.require_bridge_token: true` ou bridge externa |
| Áudio virtual | `VIRTUAL_AUDIO_DEVICE` | Para rotear TTS ao Discord/OBS/VTube |

### Exemplo seguro de `.env`

Crie ou edite o arquivo `.env` na raiz:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434/api
OLLAMA_MODEL=gemma4:31b-cloud
OLLAMA_API_KEY=

EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text

DEEPGRAM_API_KEY=

TWITCH_OAUTH=

TTS_PROVIDER=CARTESIA

ELEVENLABS_API_KEY=
ELEVENLABS_VOICE_ID=

CARTESIA_API_KEY=
CARTESIA_VOICE_ID=

AI_BRIDGE_TOKEN=troque-por-um-token-grande-e-secreto

DISCORD_TOKEN=

VIRTUAL_AUDIO_DEVICE=CABLE Input (VB-Audio Virtual Cable)
```

> Nunca compartilhe o `.env` real. Se o arquivo já tiver tokens, revogue os tokens antigos e gere novos.

---

## Instalação

### 1. Baixar/extrair o projeto

Extraia o ZIP em uma pasta sem acentos e sem espaços, por exemplo:

```bat
D:\projetoVtuberIA
```

Entre na pasta:

```bat
cd /d D:\projetoVtuberIA
```

---

### 2. Criar ambiente virtual

```bat
python -m venv .venv
```

Ative:

```bat
.venv\Scripts\activate
```

Confira a versão:

```bat
python --version
```

Recomendado: Python 3.11+.

---

### 3. Atualizar pip

```bat
python -m pip install --upgrade pip setuptools wheel
```

---

### 4. Instalar dependências

```bat
pip install -r requirements_full.txt
```

Se ocorrer erro com áudio/voz no Discord, confirme também:

```bat
pip install "py-cord[voice]>=2.6.1" PyNaCl
```

Se for usar GPU/local, instale a versão correta do PyTorch para seu CUDA conforme seu ambiente. O `requirements_full.txt` já inclui `torch>=2.5.0`, mas setups com CUDA podem exigir instalação manual.

---

### 5. Instalar FFmpeg

Baixe o FFmpeg, adicione `ffmpeg.exe` ao PATH e teste:

```bat
ffmpeg -version
```

O Discord voice depende disso para tocar áudio em chamada.

---

### 6. Instalar cabo virtual de áudio

Instale VB-Audio Virtual Cable ou alternativa.

O projeto está configurado para procurar nomes como:

```txt
CABLE Input (VB-Audio Virtual Cable)
VB-Audio Virtual Cable
VB-Cable
CABLE-A Input
CABLE-B Input
```

Use:

```bat
python tools\listar_audio.py
```

ou:

```bat
python tools\test_audio.py
```

para descobrir microfone e saída corretos.

Regra importante:

- STT deve usar seu microfone real.
- TTS deve sair no cabo virtual.
- Não coloque `CABLE Output` como microfone da IA, senão ela pode ouvir a própria voz.

---

### 7. Configurar Ollama

Instale e rode o Ollama.

Para modelo cloud, faça login:

```bat
ollama signin
```

Depois baixe/puxe o modelo configurado:

```bat
ollama pull gemma4:31b-cloud
```

Para embeddings da memória:

```bat
ollama pull nomic-embed-text
```

Confirme que o servidor local está ativo em:

```txt
http://127.0.0.1:11434/api
```

No `.env`:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434/api
OLLAMA_API_KEY=sua-chave-se-usar-cloud
```

---

### 8. Configurar Deepgram

Crie uma chave no painel da Deepgram e coloque no `.env`:

```env
DEEPGRAM_API_KEY=sua_chave_deepgram
```

No `config/config.yaml`, o STT já está configurado para:

```yaml
stt:
  enabled: true
  provider: deepgram
  deepgram:
    model: nova-3
    language: pt-BR
```

---

### 9. Configurar TTS

O projeto suporta vários provedores.

No `config/config.yaml`:

```yaml
tts:
  enabled: true
  provider: tts2
  tts2:
    engine: cartesia
```

#### Opção A — Cartesia

No `.env`:

```env
TTS_PROVIDER=CARTESIA
CARTESIA_API_KEY=sua_chave
CARTESIA_VOICE_ID=id_da_voz
```

No `config/config.yaml`, ajuste se quiser:

```yaml
tts:
  cartesia:
    voice_id: 'seu-voice-id'
    model_id: sonic-3
    language: pt
    output_format: wav
    sample_rate: 44100
```

#### Opção B — ElevenLabs

No `.env`:

```env
TTS_PROVIDER=elevenlabs2
ELEVENLABS_API_KEY=sua_chave
ELEVENLABS_VOICE_ID=id_da_voz
```

No `config/config.yaml`:

```yaml
tts:
  provider: tts2
  tts2:
    engine: elevenlabs
```

#### Opção C — Pocket TTS local

No `config/config.yaml`:

```yaml
tts:
  provider: pocket_tts
```

Essa opção pode exigir mais CPU/GPU, dependendo do ambiente.

#### Opção D — GPT-SoVITS local

Rode o servidor GPT-SoVITS separado em:

```txt
http://127.0.0.1:9880/tts
```

Ajuste em `constants.py` ou `config/config.yaml`:

```python
GPTSOVITS_REF_AUDIO_PATH = VOICE_DIR / "aiko.wav"
GPTSOVITS_API_URL = "http://127.0.0.1:9880/tts"
GPTSOVITS_PROMPT_TEXT = "texto exato falado no áudio de referência"
```

O arquivo de referência fica em:

```txt
voice/aiko.wav
```

---

### 10. Configurar Discord

Crie um bot no Discord Developer Portal.

Ative intents necessários, principalmente:

- Message Content Intent
- Server Members Intent, se for usar recursos de membros
- Presence Intent, se necessário

No `.env`:

```env
DISCORD_TOKEN=token_do_bot
```

No `config/config.yaml`:

```yaml
discord:
  enabled: true
  token_env: DISCORD_TOKEN
  command_prefix: "IA "
  respond_in_dm: true
  reply_in_channel: true
  voice_enabled: true
```

Configure donos/admins:

```yaml
discord:
  owner_ids:
    - "SEU_ID_DISCORD"
  admin_ids:
    - "ID_ADMIN_OPCIONAL"
```

Para pegar seu ID no Discord:

1. Ative modo desenvolvedor.
2. Clique com botão direito no seu usuário.
3. Copiar ID.

Permissões recomendadas do bot:

- Ler mensagens
- Enviar mensagens
- Entrar em canais de voz
- Falar em canais de voz
- Anexar arquivos, se usar imagens/arquivos
- Ler histórico de mensagens

---

### 11. Configurar Twitch

Gere token OAuth para IRC e coloque:

```env
TWITCH_OAUTH=oauth:seu_token
```

No `config/config.yaml`:

```yaml
twitch:
  enabled: true
  channel: nome_do_canal
  bot_username: nome_do_bot
  oauth_token_env: TWITCH_OAUTH
  reply_in_chat: true
```

Se não for usar Twitch, altere:

```yaml
twitch:
  enabled: false
```

---

### 12. Configurar VTube Studio

Instale e abra o VTube Studio.

No VTube Studio:

1. Ative API/Plugins.
2. Confirme que o WebSocket está em `ws://127.0.0.1:8001`.
3. Na primeira execução, aceite a permissão do plugin.
4. O token será salvo em:

```txt
data/cache/vtube_studio_token.json
```

No `config/config.yaml`:

```yaml
vtube_studio:
  enabled: true
  websocket_url: ws://127.0.0.1:8001
  plugin_name: Ai Hoshino
  plugin_developer: Erick
```

Para lip sync:

1. Faça o TTS sair no cabo virtual.
2. No VTube Studio, selecione o cabo virtual como microfone.
3. Vincule `MouthOpen` ao volume do microfone.

---

### 13. Configurar persona

Edite:

```txt
config/character.yaml
```

Campos principais:

```yaml
identity:
  name: "Ai Hoshino"
  host_name: "Erick"
  language: "pt-BR"
```

Personalidade:

```yaml
personality:
  core_truths:
  tone:
  speech_patterns:
  emotional_rules:
```

Lore:

```yaml
lore:
  backstory:
  world_rules:
```

Edite também:

```txt
config/persona.json
```

Esse arquivo controla:

- apelidos;
- gírias;
- referências;
- probabilidades;
- gatilhos;
- exemplos few-shot.

Exemplo:

```json
{
  "nome": "Aiko",
  "apelidos_para_erick": ["Velho", "Erick"],
  "probabilidades": {
    "apelido": 0.45,
    "giria": 0.30,
    "zueira_erick": 0.30
  }
}
```

---

### 14. Configurar memória

A memória está em:

```yaml
memory:
  enabled: true
  provider: chroma
  collection: vtuber_memory
  persist_directory: data/memory/chroma_db
  embedding_provider: ollama
  embedding_model: nomic-embed-text
```

Arquivos importantes:

```txt
data/memory/text_memory.jsonl
data/memory/chroma_db/
data/memory/memoria.md
data/memory/Leiame.md
```

A memória funciona em camadas:

1. Memória curta: histórico recente em RAM.
2. Memória textual: fatos úteis salvos em JSONL.
3. Memória vetorial: ChromaDB com busca semântica.
4. Perfis sociais: afinidade, preferências e vínculos de usuários.
5. Memória emocional: estados afetivos persistidos.

Para resetar memória, pare a aplicação e limpe com cuidado:

```txt
data/memory/text_memory.jsonl
data/memory/chroma_db/
```

Faça backup antes.

---

### 15. Configurar moderação e blacklist

Arquivo:

```txt
black.list
```

Cada linha é uma regra bloqueada. Exemplo:

```txt
format c:
del /f
rm -rf
shutdown
powershell -enc
reg delete
```

No `config/config.yaml`:

```yaml
moderation:
  enabled: true
  block_jailbreak: true
  block_nsfw: true
  block_hate_speech: true
  load_black_list_file: true
  black_list_path: black.list
```

A blacklist é usada para:

- bloquear ações perigosas do controller;
- filtrar termos antes do LLM;
- reduzir risco em Discord/Twitch.

---

## Configuração principal: `config/config.yaml`

### `app`

Define nome, idioma e timezone:

```yaml
app:
  name: Ai Hoshino
  locale: pt-BR
  timezone: America/Sao_Paulo
```

### `runtime`

Controla o modo console:

```yaml
runtime:
  mode: console
  console_wants_voice: true
  console_wait_for_response: true
```

### `audio`

Define microfone e saída:

```yaml
audio:
  devices:
    input:
      mic_device_index: null
    output:
      device_name: 'CABLE Input (VB-Audio Virtual Cable)'
```

Use `null` para autodetectar ou coloque índice/nome manualmente.

### `stt`

Configura fala para texto:

```yaml
stt:
  enabled: true
  provider: deepgram
  auto_start_microphone: true
```

### `llm_text`

Configura o modelo de conversa:

```yaml
llm_text:
  model: gemma4:31b-cloud
  context_size: 8192
  max_tokens: 260
  temperature: 0.62
```

### `llm_image`

Configura visão/análise visual:

```yaml
llm_image:
  model: qwen3-vl:cloud
  vision_enabled: true
  max_tokens: 3500
```

### `vision`

Controla captura de tela e OCR:

```yaml
vision:
  hotkey_enabled: true
  hotkey: right shift
  ocr_enabled: true
```

### `tts`

Configura voz:

```yaml
tts:
  enabled: true
  provider: tts2
  tts2:
    engine: cartesia
```

### `orchestrator`

Controla fila, timeout e roteamento:

```yaml
orchestrator:
  turn_timeout_seconds: 45
  auto_speak: true
  allow_image_route: true
  allow_plugin_actions: true
```

### `server_mode`

Controla quando a IA responde espontaneamente:

```yaml
server_mode:
  enabled: true
  wake_words: ["ai", "ia", "aiko", "ayko", "ai hoshino"]
```

### `security`

Protege serviços locais:

```yaml
security:
  bind_localhost_only: true
  allowed_client_ips: ["127.0.0.1", "::1"]
  require_bridge_token: true
```

### `plugins`

Controla quais plugins carregam:

```yaml
plugins:
  auto_discovery: true
  enabled:
    - clock_plugin
    - mood_plugin
    - core_commands_plugin
    - ai_middleware_plugin
    - controller_plugin
    - content_moderation_plugin
```

### `controller`

Controla automação local:

```yaml
controller:
  enabled: true
  permissions:
    browser: true
    applications: true
    files: true
    system_keys: true
    network: true
```

Se quiser máxima segurança, deixe `files`, `system_keys` e `applications` como `false`.

### `autonomy`

Controla falas proativas:

```yaml
autonomy:
  enabled: true
  invasiveness: 0.28
  min_seconds_between_proactive_speech: 90
```

Quanto maior `invasiveness`, mais ativa ela fica.

### `patience`

Controla reação ao silêncio:

```yaml
patience:
  enabled: true
  trigger_after_seconds: 24
  cooldown_seconds: 45
```

### `discord`

Controla bot Discord:

```yaml
discord:
  enabled: true
  command_prefix: "IA "
  voice_enabled: true
```

### `twitch`

Controla Twitch:

```yaml
twitch:
  enabled: true
  channel: onlym3e_
  bot_username: onlym3e_
```

---

## Como executar

### Método 1 — Manual

Na pasta do projeto:

```bat
cd /d D:\projetoVtuberIA
.venv\Scripts\activate
python main.py
```

Aguarde os logs. Quando a aplicação iniciar, ela carrega:

- plugins;
- prompt/persona;
- memória;
- dispositivos de áudio;
- VTube Studio;
- STT;
- Twitch;
- Discord;
- segurança;
- autonomia;
- console.

---

### Método 2 — BAT

Edite o arquivo:

```txt
start_ai_hoshino_python_bridge.bat
```

Troque o caminho:

```bat
cd /d D:\projetoVtuberIA
```

Depois execute o `.bat`.

---

## Comandos do console

Ao rodar `python main.py`, o console aceita comandos.

### Conversa

```txt
/chat sua mensagem
```

Envia texto sem voz.

```txt
/say sua mensagem
```

Envia texto e faz a IA responder com voz.

### Visão

```txt
/vision
```

Captura/análise visual.

```txt
/vision C:\caminho\imagem.png descreve a imagem
```

Analisa uma imagem específica.

```txt
/vision-auto on
/vision-auto off
```

Liga/desliga visão automática.

A hotkey padrão de visão é:

```txt
Right Shift
```

### Autonomia e paciência

```txt
/autonomia on
/autonomia off
```

```txt
/patience on
/patience off
```

### Status e verificação

```txt
/status
```

Mostra estado geral.

```txt
/verify
```

Verifica serviços, comandos, visão e dependências.

### Atualização de sistema

```txt
/update texto da atualização
```

Registra uma atualização de contexto/sistema.

### Encerrar

```txt
/quit
/exit
```

---

## Comandos de controller

O `controller_plugin` oferece comandos como:

```txt
/controller
/browser
/url
/app
/google
/type
/key
/hotkey
/erase
/remembermode
/autonomy
```

Exemplos:

```txt
/url https://google.com
```

```txt
/google melhores configurações OBS para vtuber
```

```txt
/app chrome
```

```txt
/type texto para digitar na janela atual
```

```txt
/hotkey ctrl shift esc
```

O controller passa pela `black.list`. Se a ação tiver termo bloqueado, ela é recusada.

---

## Comandos do Discord

O prefixo padrão é:

```txt
IA 
```

Comandos comuns:

```txt
IA ping
IA status
IA start
IA stop
IA entrar
IA sair
IA ajuda
IA mcp ligar
IA mcp desligar
IA visão ligar
IA visão desligar
IA arte garota cyberpunk com cabelo roxo
```

### Voz no Discord

Para usar voz:

1. Entre em um canal de voz.
2. Digite:

```txt
IA entrar
```

3. Fale a wake word configurada, por exemplo:

```txt
ia
```

4. Para sair:

```txt
IA sair
```

Configurações relevantes:

```yaml
discord:
  voice_enabled: true
  voice_wake_words: ["ia"]
  discord_voice_volume: 1.0
```

### Segurança no Discord

Comandos sensíveis usam:

```yaml
discord:
  owner_only_commands: true
  owner_ids:
    - "SEU_ID"
  admin_ids: []
```

Mantenha isso ligado.

---

## Como funciona cada parte

### `main.py`

É o ponto de entrada. Ele:

- configura logs;
- chama `build_application()`;
- inicia a aplicação;
- mantém o loop rodando;
- encerra tudo com segurança ao receber Ctrl+C.

### `app/bootstrap.py`

Monta o projeto inteiro. Cria:

- `ConfigLoader`;
- `AppState`;
- `EventBus`;
- memória;
- STT;
- TTS;
- Discord;
- Twitch;
- VTube Studio;
- controller;
- web research;
- autonomy engine;
- security monitor;
- plugin manager;
- orchestrator.

Também cria diretórios se não existirem:

```txt
data/
data/memory/
data/memory/chroma_db/
data/cache/
data/logs/
plugins/
```

### `app/application.py`

Gerencia o ciclo de vida:

- carrega plugins;
- carrega prompt/persona;
- inicia memória;
- detecta áudio;
- conecta VTube Studio;
- inicia orquestrador;
- inicia STT;
- inicia Discord/Twitch;
- inicia autonomia;
- abre loop do console;
- configura hotkey de visão;
- configura monitor de paciência.

### `ConfigLoader`

Lê:

- `config/config.yaml`;
- `.env`;
- valores padrão;
- variáveis por caminho, como `tts.provider` ou `discord.enabled`.

### `EventBus`

Permite serviços publicarem eventos internos, por exemplo:

- STT começou/parou;
- LLM iniciou/finalizou;
- TTS começou/finalizou;
- controller executou ação;
- VTube conectou;
- erro de sistema.

### `AppState`

Guarda estado compartilhado:

- aplicação rodando;
- usuário falando;
- IA pensando;
- IA falando;
- histórico recente;
- permissões;
- vínculos sociais;
- emoção atual;
- modo Twitch/memória/controller;
- flags de visão/autonomia.

### `OrchestratorModule`

É o coração do projeto.

Ele recebe um `TurnContext` e decide:

- se é texto, voz, Discord, Twitch ou visão;
- se usa resposta curta ou profunda;
- se precisa de memória;
- se chama plugins;
- se chama controller;
- se chama LLM de texto ou imagem;
- se fala com TTS;
- se salva conversa/memória;
- se envia resposta ao Discord/Twitch.

### `LLMText`

Responsável por montar payload e chamar o modelo de texto.

Ele considera:

- prompt de sistema;
- persona;
- histórico;
- injections;
- memória;
- token budget;
- stop strings;
- temperatura;
- top-p/top-k;
- modo baixa latência;
- remoção de `<think>` quando configurado.

### `LLMImagem`

Responsável por visão e imagens.

Usa modelos como:

```yaml
qwen3-vl:cloud
gemma3:27b-cloud
```

Pode analisar:

- screenshot;
- imagem recebida no Discord;
- imagem local;
- OCR da tela;
- contexto visual curto.

### `MemoryModule`

Gerencia memória.

Funções principais:

- inicializar ChromaDB;
- carregar `text_memory.jsonl`;
- salvar fatos;
- consultar memórias relevantes;
- compactar memórias;
- transformar eventos sociais em contexto;
- injetar memórias no prompt.

### `CustomPromptModule`

Monta prompt customizado com:

- `character.yaml`;
- regras;
- lore;
- modo atual;
- injections dos plugins;
- atualizações de sistema.

### `PersonaRuntime`

Aplica personalidade dinâmica:

- apelidos;
- gírias;
- zoeira leve;
- referências;
- few-shots;
- gatilhos por tema.

A probabilidade vem de `config/persona.json`.

### `PluginManager`

Descobre e carrega plugins da pasta `plugins`.

Cada plugin pode:

- adicionar comandos;
- fornecer contexto;
- modificar injections;
- executar ações;
- responder comandos diretos.

### `ContentModerationPlugin`

Aplica filtros:

- jailbreak;
- NSFW;
- hate speech;
- blacklist customizada;
- redaction ou bloqueio.

### `ControllerService`

Executa automação local permitida.

Pode:

- abrir navegador;
- abrir URL;
- pesquisar no Google;
- abrir aplicativos mapeados;
- digitar texto;
- enviar hotkeys;
- manipular arquivos permitidos;
- baixar/abrir arquivos, conforme permissões.

Sempre verifique `black.list` e permissões antes de liberar.

### `STTService`

Transforma fala em texto.

No setup atual usa Deepgram:

- streaming;
- idioma pt-BR;
- endpointing rápido;
- echo guard para evitar que a IA escute a própria voz;
- suporte a push-to-talk/open listen.

### `TTSService` / `TTS2Service`

Transforma texto em áudio.

- `TTSService`: pipeline local/Pocket/GPT-SoVITS.
- `TTS2Service`: pipeline Cartesia/ElevenLabs.

Também gerencia:

- chunks;
- playback;
- saída no dispositivo correto;
- integração com VTube Studio;
- limpeza de arquivos temporários.

### `DiscordChatService`

Cuida do Discord.

Recursos:

- conexão do bot;
- leitura de mensagens;
- resposta no canal;
- DMs;
- comandos por prefixo;
- voz em chamada;
- captura de áudio;
- STT em blocos;
- envio de TTS para chamada;
- análise de imagens;
- recebimento de arquivos;
- propostas de DM com aprovação;
- comandos owner/admin.

### `TwitchChatService`

Cuida do chat Twitch.

Recursos:

- leitura de mensagens;
- cooldown por usuário;
- filtro de links;
- limite de caracteres;
- resposta no chat;
- integração com memória social.

### `VTubeStudioService`

Controla o avatar.

Recursos:

- autenticação com token;
- hotkeys;
- parâmetros;
- emotes;
- conexão WebSocket;
- mudança de expressão conforme texto/estado.

### `AutonomyEngine`

Permite a IA agir de forma proativa, com limites.

Controla:

- cooldown;
- pontuação social;
- propostas de DM;
- ações por hora;
- aprovação para ações médias;
- logs.

### `SecurityMonitorService`

Registra eventos de segurança.

Arquivos:

```txt
data/logs/security.jsonl
data/logs/security_report.json
```

---

## Como testar se tudo está funcionando

### Teste 1 — Ambiente

```bat
python --version
pip list
```

### Teste 2 — Áudio

```bat
python tools\listar_audio.py
```

ou:

```bat
python tools\test_audio.py
```

### Teste 3 — Ollama

```bat
ollama list
```

Teste API:

```bat
curl http://127.0.0.1:11434/api/tags
```

### Teste 4 — Console sem voz

```txt
/chat ping
```

### Teste 5 — Console com voz

```txt
/say fala um oi curto
```

### Teste 6 — Visão

```txt
/vision descreve minha tela em uma frase
```

ou aperte:

```txt
Right Shift
```

### Teste 7 — Discord

No canal:

```txt
IA ping
IA status
```

### Teste 8 — Discord voz

```txt
IA entrar
```

Fale:

```txt
ia, você está me ouvindo?
```

### Teste 9 — VTube Studio

Veja se o token foi criado:

```txt
data/cache/vtube_studio_token.json
```

Teste uma fala com TTS e confira se a boca mexe.

---

## Problemas comuns

### A IA não responde

Verifique:

- `python main.py` está rodando?
- O modelo Ollama existe?
- `OLLAMA_BASE_URL` está correto?
- `DISCORD_TOKEN` está correto?
- `discord.enabled` ou `twitch.enabled` estão ligados?
- O canal está permitido em `allowed_channel_ids`?
- A mensagem tem wake word?

### Erro de Deepgram

Verifique:

```env
DEEPGRAM_API_KEY=
```

E no YAML:

```yaml
stt:
  provider: deepgram
```

Se a chave estiver vazia, STT não funciona.

### A IA escuta a própria voz

Não use cabo virtual como microfone de entrada.

Correto:

- Entrada/STT: microfone real.
- Saída/TTS: `CABLE Input`.
- VTube Studio/OBS/Discord: escutam o cabo virtual.

### Discord voz não toca

Verifique:

- FFmpeg no PATH.
- Permissão do bot para falar.
- `voice_enabled: true`.
- `PyNaCl` instalado.
- Bot está no canal.
- Volume `discord_voice_volume`.

### VTube Studio não conecta

Verifique:

- VTube Studio aberto.
- API de plugins ativada.
- WebSocket em `127.0.0.1:8001`.
- Permissão aceita na primeira conexão.
- Apague `data/cache/vtube_studio_token.json` se precisar reautorizar.

### TTS não sai

Verifique:

- `tts.enabled: true`.
- Provider correto.
- Chave Cartesia/ElevenLabs.
- `CARTESIA_VOICE_ID` ou `ELEVENLABS_VOICE_ID`.
- Dispositivo de saída.
- Cabo virtual instalado.

### Memória não funciona

Verifique:

- `memory.enabled: true`.
- `ollama pull nomic-embed-text`.
- `data/memory/chroma_db` gravável.
- `OLLAMA_BASE_URL` funcionando.

### Controller bloqueia comando

Verifique:

- `black.list`;
- `controller.permissions`;
- se o comando contém termo proibido;
- se `pyautogui_failsafe` foi ativado por mover o mouse para o canto da tela.

---

## Segurança recomendada

Antes de usar publicamente:

1. Troque todos os tokens.
2. Não publique `.env`.
3. Configure `owner_ids` corretamente.
4. Restrinja `allowed_channel_ids` no Discord.
5. Deixe `owner_only_commands: true`.
6. Revise `controller.permissions`.
7. Mantenha `security.bind_localhost_only: true`.
8. Mantenha `security.require_bridge_token: true`.
9. Teste em servidor Discord privado.
10. Teste Twitch em canal alternativo ou offline.
11. Revise `black.list`.
12. Monitore `data/logs/security.jsonl`.

Configuração mais segura para início:

```yaml
controller:
  enabled: true
  permissions:
    browser: true
    applications: false
    files: false
    system_keys: false
    network: false

discord:
  owner_only_commands: true
  allowed_channel_ids:
    - "ID_DO_CANAL_DE_TESTE"

twitch:
  enabled: false

autonomy:
  enabled: false
```

Depois ligue recursos aos poucos.

---

## Personalização rápida

### Trocar nome da IA

Edite:

```txt
constants.py
config/character.yaml
config/config.yaml
config/persona.json
```

Campos:

```python
HOST_AI_NAME = "Ai Hoshino"
HOST_NAME = "Erick"
```

```yaml
identity:
  name: "Ai Hoshino"
  host_name: "Erick"
```

### Trocar modelo principal

No `.env`:

```env
OLLAMA_MODEL=gemma4:31b-cloud
```

No `config/config.yaml`:

```yaml
llm_text:
  model: gemma4:31b-cloud
```

### Trocar voz

Para Cartesia:

```env
CARTESIA_VOICE_ID=novo_voice_id
```

Para ElevenLabs:

```env
ELEVENLABS_VOICE_ID=novo_voice_id
```

### Desligar Discord

```yaml
discord:
  enabled: false
```

### Desligar Twitch

```yaml
twitch:
  enabled: false
```

### Desligar VTube Studio

```yaml
vtube_studio:
  enabled: false
```

### Desligar autonomia

```yaml
autonomy:
  enabled: false

patience:
  enabled: false
```

---

## Checklist de primeira execução

- [ ] Python instalado.
- [ ] Ambiente virtual criado.
- [ ] Dependências instaladas.
- [ ] FFmpeg no PATH.
- [ ] Ollama rodando.
- [ ] Modelo principal baixado/configurado.
- [ ] Modelo de embedding baixado.
- [ ] `.env` preenchido.
- [ ] `DISCORD_TOKEN` configurado, se usar Discord.
- [ ] `DEEPGRAM_API_KEY` configurada, se usar STT.
- [ ] Chave TTS configurada.
- [ ] Cabo virtual instalado.
- [ ] Microfone real selecionado.
- [ ] VTube Studio aberto, se usar avatar.
- [ ] `owner_ids` configurado.
- [ ] `black.list` revisado.
- [ ] Teste `/chat ping`.
- [ ] Teste `/say oi`.
- [ ] Teste `IA ping` no Discord.
- [ ] Teste `IA entrar` em call, se usar voz.

---

## Licença e responsabilidade

Este é um projeto experimental. A IA pode gerar respostas inadequadas, especialmente em ambientes públicos como Discord e Twitch. Use moderação, blacklist, limites de canal e permissões de dono/admin.

Você é responsável por:

- tokens usados;
- permissões concedidas ao bot;
- conteúdo enviado publicamente;
- automações locais executadas;
- uso de APIs pagas;
- conformidade com regras de Discord, Twitch e serviços terceiros.

---

## Resumo final

Para rodar o básico:

```bat
cd /d D:\projetoVtuberIA
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_full.txt
python tools\listar_audio.py
python main.py
```

Depois teste:

```txt
/chat ping
/say oi
/status
/verify
```

Para Discord:

```txt
IA ping
IA status
IA entrar
IA sair
```

Para stream/avatar:

1. Abra VTube Studio.
2. Ligue API de plugins.
3. Configure cabo virtual.
4. Rode `python main.py`.
5. Teste TTS.
6. Capture o avatar no OBS.
