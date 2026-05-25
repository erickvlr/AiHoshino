import pyaudio
import audioop
import time


CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

# segundos ouvindo cada dispositivo
TEST_DURATION = 3

# threshold de volume para considerar "fala"
# se estiver sensível demais, aumente
# se não detectar sua voz, diminua
VOICE_THRESHOLD = 700


def testar_microfone(p, device_index):
    """
    Testa um dispositivo de entrada por alguns segundos
    e retorna se detectou fala, além do maior volume RMS.
    """
    stream = None
    max_rms = 0
    detectou_fala = False

    try:
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=CHUNK,
        )

        print(f"   Testando por {TEST_DURATION}s... fale agora.")

        start = time.time()

        while time.time() - start < TEST_DURATION:
            data = stream.read(CHUNK, exception_on_overflow=False)
            rms = audioop.rms(data, 2)  # 2 bytes = int16

            if rms > max_rms:
                max_rms = rms

            if rms >= VOICE_THRESHOLD:
                detectou_fala = True

        return detectou_fala, max_rms

    except Exception as e:
        print(f"   Erro ao testar dispositivo: {e}")
        return False, 0

    finally:
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass


def listar_e_testar_dispositivos():
    p = pyaudio.PyAudio()

    print("=" * 70)
    print("LISTA E TESTE DE DISPOSITIVOS DE ÁUDIO (INPUT)")
    print("=" * 70)
    print(f"Threshold de voz atual: {VOICE_THRESHOLD}")
    print("Quando cada dispositivo for testado, fale perto do microfone.")
    print("=" * 70)

    resultados = []

    total_devices = p.get_device_count()

    for i in range(total_devices):
        try:
            device = p.get_device_info_by_index(i)

            name = device.get("name", "Desconhecido")
            max_input = int(device.get("maxInputChannels", 0))
            max_output = int(device.get("maxOutputChannels", 0))
            default_rate = int(device.get("defaultSampleRate", 0))
            host_api = device.get("hostApi", -1)

            print("-" * 70)
            print(f"Index: {i}")
            print(f"Nome: {name}")
            print(f"Host API: {host_api}")
            print(f"Canais de entrada: {max_input}")
            print(f"Canais de saída: {max_output}")
            print(f"Sample rate padrão: {default_rate}")

            if max_input > 0:
                detectou_fala, max_rms = testar_microfone(p, i)

                print(f"   Pico RMS: {max_rms}")
                print(f"   Fala detectada: {detectou_fala}")

                resultados.append({
                    "index": i,
                    "name": name,
                    "detectou_fala": detectou_fala,
                    "max_rms": max_rms,
                    "sample_rate": default_rate,
                })
            else:
                print("   Sem entrada de áudio.")

        except Exception as e:
            print(f"[ERRO] Não foi possível ler o dispositivo {i}: {e}")

    print("\n" + "=" * 70)
    print("RESUMO")
    print("=" * 70)

    encontrados = [r for r in resultados if r["detectou_fala"]]

    if encontrados:
        print("Dispositivos que detectaram sua fala:\n")
        for r in encontrados:
            print(f"[OK] Index: {r['index']}")
            print(f"     Nome: {r['name']}")
            print(f"     Pico RMS: {r['max_rms']}")
            print(f"     Sample rate: {r['sample_rate']}")
            print("-" * 70)

        melhor = max(encontrados, key=lambda x: x["max_rms"])
        print("Melhor candidato para INPUT_DEVICE_INDEX:")
        print(f"{melhor['index']}  ->  {melhor['name']}")
    else:
        print("Nenhum dispositivo detectou fala acima do threshold.")
        print("Tente:")
        print("- falar mais perto do microfone")
        print("- aumentar TEST_DURATION")
        print("- diminuir VOICE_THRESHOLD")

    print("=" * 70)

    p.terminate()


if __name__ == "__main__":
    listar_e_testar_dispositivos()