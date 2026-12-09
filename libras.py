import os
import pickle
import time
from collections import deque, Counter

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

MODEL_PATH = "modelo_libras.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Modelo ainda não existe. Execute primeiro coletar_dados.py e treinar_modelo.py."
    )

with open(MODEL_PATH, "rb") as arquivo:
    modelo = pickle.load(arquivo)

feature_names = getattr(modelo, "feature_names_in_", None)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Não foi possível abrir a webcam. Verifique a câmera e a permissão.")

ok, frame_teste = camera.read()
if not ok or frame_teste is None:
    camera.release()
    raise RuntimeError("A webcam abriu, mas não entregou imagens. Feche outros aplicativos que possam estar usando-a.")

historico = deque(maxlen=9)
palavra = ""
ultimo_sinal = ""
frames_estavel = 0
sinal_confirmado = ""
ultimo_registro = 0.0
sinal_pendente = ""

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(rgb)

        letra = "Aguardando sinal"
        confianca = 0.0

        if resultado.multi_hand_landmarks:
            mao = resultado.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, mao, mp_hands.HAND_CONNECTIONS)

            dados = []
            for ponto in mao.landmark:
                dados.extend([ponto.x, ponto.y, ponto.z])

            dados_array = np.asarray(dados, dtype=float).reshape(1, -1)
            if feature_names is not None:
                entrada = pd.DataFrame(dados_array, columns=feature_names)
            else:
                entrada = dados_array

            previsao = str(modelo.predict(entrada)[0]).upper()
            letra = previsao

            if hasattr(modelo, "predict_proba"):
                probabilidades = modelo.predict_proba(entrada)[0]
                confianca = float(np.max(probabilidades))

            historico.append(previsao)

            if len(historico) == historico.maxlen:
                candidata, frequencia = Counter(historico).most_common(1)[0]
                consistencia = frequencia / len(historico)

                if candidata == previsao and consistencia >= 0.75:
                    letra = candidata
                    if candidata == ultimo_sinal:
                        frames_estavel += 1
                    else:
                        ultimo_sinal = candidata
                        frames_estavel = 1

                    # Confirma após o sinal permanecer estável por vários frames.
                    if confianca >= 0.60 and frames_estavel >= 12:
                        sinal_pendente = candidata
                else:
                    ultimo_sinal = ""
                    frames_estavel = 0
                    sinal_pendente = ""

            agora = time.monotonic()
            if (sinal_pendente and sinal_pendente != sinal_confirmado
                    and agora - ultimo_registro >= 1.2):
                palavra += sinal_pendente
                sinal_confirmado = sinal_pendente
                ultimo_registro = agora
                print(f"Letra adicionada: {sinal_pendente}  |  Palavra: {palavra}")

        else:
            historico.clear()
            ultimo_sinal = ""
            frames_estavel = 0
            sinal_pendente = ""
            sinal_confirmado = ""

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 145), (25, 25, 25), -1)
        cv2.putText(frame, f"Letra detectada: {letra}", (15, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 120), 2)
        if confianca:
            cv2.putText(frame, f"Confianca: {confianca * 100:.1f}%", (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.putText(frame, f"Palavra: {palavra if palavra else '_'}", (15, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
        cv2.putText(frame, "ESPACO: espaço | BACKSPACE: apagar | C: limpar | ESC/Q: sair",
                    (15, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

        cv2.imshow("DatiloVision | Reconhecimento", frame)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in (ord("q"), 27):
            break
        elif tecla == 32:
            palavra += " "
            sinal_confirmado = ""
        elif tecla == 8:
            palavra = palavra[:-1]
            sinal_confirmado = ""
        elif tecla in (ord("c"), ord("C")):
            palavra = ""
            sinal_confirmado = ""

camera.release()
cv2.destroyAllWindows()
