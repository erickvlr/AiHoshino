🧠 Como funciona a memória da Ai


1. Tipos de memória (camadas)
🔹 1. Curto prazo (chat)
Vem do signals.history
Usado pra contexto imediato da conversa
Ex: últimas mensagens que você falou
👉 Isso é o que evita ela “se perder” no diálogo



🔹 2. Memória vetorial (ChromaDB)

Arquivo principal:
👉Armazenada em:
./memories/chroma.db
Cada memória vira um documento vetorial
Consulta por similaridade semântica (RAG)
Exemplo real salvo:
usuario gosta de animes.
usuario estava assistindo anime de bruxas.
👉 Quando você fala algo parecido depois, ela recupera isso

🔹 3. Memória extraída automaticamente

A cada ~20 mensagens:
Ela roda isso:
_extract_memories_from_dialogue()
E transforma conversa em fatos como:
preferências
hábitos
relações
padrões

👉 Isso é o que faz ela “aprender com o tempo”



🔹 4. Perfis sociais (Twitch / Discord)

Ela cria perfis tipo:
username:
  relationship_stage
  trust_score
  preferences
  inside_jokes
E depois transforma isso em memória vetorial também:
_sync_profiles_to_vector_memory()
👉 Isso cria sensação de continuidade emocional

🔹 5. Memória em fila (tempo real)

Fila:

signals.twitchMemoryQueue
guarda eventos importantes
depois joga no banco vetorial
🔁 Como ela usa a memória
Na hora de responder:
Monta uma query:
_build_query()
Busca no Chroma:
_query_memories(query)
Injeta no prompt:
Ai lembra destas coisas:
- Erick gosta de anime
- Erick costuma assistir à noite

👉 Isso entra direto no LLM antes da resposta