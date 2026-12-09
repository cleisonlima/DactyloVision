import csv
import os
import cv2
import mediapipe as mp

DATA_DIR = "dataset"
CSV_PATH = os.path.join(DATA_DIR, "dados_libras.csv")
os.makedirs(DATA_DIR, exist_ok=True)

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

arquivo_novo = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands, open(CSV_PATH, "a", newline="", encoding="utf-8") as arquivo:

    writer = csv.writer(arquivo)
    if arquivo_novo:
        writer.writerow(
            [f"p{i}_{eixo}" for i in range(21) for eixo in ("x", "y", "z")]
            + ["letra"]
        )

    letra_atual = "A"
    total_sessao = 0
    ultimo_dado = None

    print("\nDATILOVISION - COLETA DE DADOS")
    print("Digite uma letra de A a Z na janela da webcam.")
    print("Faça o sinal, aguarde a mão ser detectada e pressione ESPAÇO para salvar.")
    print("Pressione ESC para sair.\n")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Não foi possível ler a webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(rgb)
        ultimo_dado = None

        if resultado.multi_hand_landmarks:
            mao = resultado.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, mao, mp_hands.HAND_CONNECTIONS)
            ultimo_dado = []
            for ponto in mao.landmark:
                ultimo_dado.extend([ponto.x, ponto.y, ponto.z])

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 115), (25, 25, 25), -1)
        cv2.putText(frame, f"LETRA SELECIONADA: {letra_atual}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 120), 2)
        cv2.putText(frame, f"Exemplos salvos nesta sessao: {total_sessao}", (15, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        status = "MAO DETECTADA - ESPACO salva" if ultimo_dado else "Mostre uma mao para a camera"
        cv2.putText(frame, status, (15, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 220, 255), 1)

        cv2.imshow("DatiloVision | Coleta", frame)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla == 27:
            break
        elif tecla == 32 and ultimo_dado is not None:
            writer.writerow(ultimo_dado + [letra_atual])
            arquivo.flush()
            total_sessao += 1
            print(f"Salvo: {letra_atual} (total nesta sessão: {total_sessao})")
        elif ord("a") <= tecla <= ord("z"):
            letra_atual = chr(tecla).upper()
        elif ord("A") <= tecla <= ord("Z"):
            letra_atual = chr(tecla)

camera.release()
cv2.destroyAllWindows()
print(f"\nColeta encerrada. Dados gravados em: {CSV_PATH}")
