import pyaudio


p = pyaudio.PyAudio()

print("=" * 60)
print("MICROFONES DISPONIVEIS")
print("=" * 60)

for i in range(p.get_device_count()):
    try:
        dev = p.get_device_info_by_index(i)

        if dev.get("maxInputChannels") > 0:
            print(f"[{i}] {dev.get('name')}")

    except Exception as e:
        print(f"Erro no dispositivo {i}: {e}")

print("\n" + "=" * 60)
print("SAIDAS DE AUDIO (SPEAKERS)")
print("=" * 60)

for i in range(p.get_device_count()):
    try:
        dev = p.get_device_info_by_index(i)

        if dev.get("maxOutputChannels") > 0:
            print(f"[{i}] {dev.get('name')}")

    except Exception as e:
        print(f"Erro no dispositivo {i}: {e}")

print("\n" + "=" * 60)
print("DISPOSITIVOS PADRAO DO SISTEMA")
print("=" * 60)

try:
    default_input = p.get_default_input_device_info()
    print(f"Microfone padrao: [{default_input['index']}] {default_input['name']}")
except Exception:
    print("Nenhum microfone padrao detectado")

try:
    default_output = p.get_default_output_device_info()
    print(f"Saida padrao: [{default_output['index']}] {default_output['name']}")
except Exception:
    print("Nenhuma saida padrao detectada")

p.terminate()
