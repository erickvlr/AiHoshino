from __future__ import annotations

from typing import Dict, List

from plugins.base import BasePlugin


class CoreCommandsPlugin(BasePlugin):
    name = 'core_commands_plugin'

    def get_commands(self) -> List[str]:
        return ['/stop', '/play', '/devices', '/help']

    async def handle_command(self, command_name: str, args: List[str], raw_text: str) -> Dict[str, object] | None:
        services = self.context.services or {}
        stt = services.get('stt')
        audio_devices = services.get('audio_devices')
        if command_name == '/stop':
            if stt is not None:
                await stt.pause()
            return {'handled': True, 'should_speak': True, 'response_text': 'Escuta do microfone pausada.'}
        if command_name == '/play':
            if stt is not None:
                await stt.resume()
            return {'handled': True, 'should_speak': True, 'response_text': 'Escuta do microfone reativada.'}
        if command_name == '/devices':
            if audio_devices is None:
                return {'handled': True, 'should_speak': False, 'response_text': 'Serviço de áudio indisponível.'}
            payload = await audio_devices.refresh()
            inputs = [f"[{d['index']}] {d['name']} ({d['host_name']})" for d in payload['devices'] if d['is_input']]
            outputs = [f"[{d['index']}] {d['name']} ({d['host_name']})" for d in payload['devices'] if d['is_output']]
            text = 'Entradas:\n' + ('\n'.join(inputs) if inputs else 'Nenhuma') + '\n\nSaídas:\n' + ('\n'.join(outputs) if outputs else 'Nenhuma')
            return {'handled': True, 'should_speak': False, 'response_text': text}
        if command_name == '/help':
            text = (
                'Comandos:\n'
                '/chat texto - fala com a IA pelo console sem voz.\n'
                '/say texto - fala com a IA pelo console usando voz/TTS.\n'
                '/vision caminho pergunta - analisa uma imagem local com o modelo de visao.\n'
                '/update texto - envia uma atualizacao de sistema para a Ai usar como contexto.\n'
                '/status - mostra o estado atual dos servicos.\n'
                '/verify - verifica se os terminais/servicos principais estao ligados.\n'
                '/ai - mostra se o middleware anti-RPG da Ai esta ativo.\n'
                '/controller - mostra o status do controller.\n'
                'Caminhos locais: diga algo como \"Ai, leia a pasta C:\\\\meu_projeto e corrija os erros\".\n'
                '/browser [url] - abre navegador.\n'
                '/url URL - abre um link.\n'
                '/app nome - abre um aplicativo mapeado.\n'
                '/autonomy modo - ajusta o modo de autonomia.\n'
                '/remembermode modo - ajusta o modo de memória.\n'
                '/stop - pausa o microfone.\n'
                '/play - reativa o microfone.\n'
                '/devices - lista dispositivos de audio.\n'
                '/exit - encerra a aplicacao.'
            )
            return {'handled': True, 'should_speak': False, 'response_text': text}
        return None


PLUGIN_CLASS = CoreCommandsPlugin
