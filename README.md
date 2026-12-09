# DactyloVision

**DactyloVision** é um protótipo acadêmico de reconhecimento visual da datilologia estática da Língua Brasileira de Sinais (Libras). O sistema utiliza a webcam para detectar pontos da mão, coleta amostras rotuladas e treina um classificador para reconhecer letras.

> Este projeto reconhece configurações de mão estáticas. Não é um tradutor completo de Libras e não interpreta movimentos, gramática, expressões faciais ou frases.

## Funcionalidades

- Detecção da mão em tempo real com MediaPipe.
- Coleta de pontos tridimensionais dos 21 pontos da mão.
- Treinamento de modelo `Random Forest` com scikit-learn.
- Reconhecimento estável por meio de histórico de previsões.
- Montagem de uma palavra e atalhos de edição na janela da webcam.
- Separação automática dos dados em conjuntos de treino e teste.

## Requisitos

- Windows
- Python 3.10 ou 3.11
- Webcam
- Acesso à câmera para Python

As principais dependências estão listadas em `requirements.txt`: MediaPipe, OpenCV, NumPy, pandas e scikit-learn.

## Instalação

No diretório do projeto, crie e ative um ambiente virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Como usar

### 1. Coletar dados

```powershell
python coletar_dados.py
```

Na janela da webcam:

- Pressione `A` a `Z` para selecionar o rótulo da letra.
- Posicione a configuração de mão correspondente diante da câmera.
- Pressione `ESPAÇO` para salvar uma amostra.
- Pressione `ESC` para encerrar.

É recomendável coletar pelo menos 50 amostras por letra e variar distância, posição, orientação e iluminação. Dados coletados de várias pessoas aumentam a capacidade de generalização.

Os exemplos são registrados em `dataset/dados_libras.csv`.

### 2. Treinar o modelo

```powershell
python treinar_modelo.py
```

O script divide os dados em treino e teste, treina o modelo e mostra a acurácia e o relatório por classe. O modelo é salvo em `modelo_libras.pkl`.

### 3. Reconhecer letras

```powershell
python libras.py
```

Atalhos durante o reconhecimento:

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Adiciona um espaço |
| `BACKSPACE` | Remove o último caractere |
| `C` | Limpa a palavra |
| `Q` ou `ESC` | Fecha o aplicativo |

## Estrutura do projeto

```text
DactyloVision/
├── coletar_dados.py       # Interface para coleta das amostras
├── treinar_modelo.py      # Treinamento e avaliação do modelo
├── libras.py              # Reconhecimento em tempo real
├── dataset/
│   └── dados_libras.csv   # Conjunto de dados coletado
├── modelo_libras.pkl      # Modelo treinado
├── requirements.txt       # Dependências Python
└── LEIA-ME.txt            # Instruções rápidas em texto simples
```

## Como funciona

1. MediaPipe identifica 21 pontos da mão em cada frame.
2. Cada ponto fornece coordenadas `x`, `y` e `z`, formando 63 características.
3. O classificador `RandomForestClassifier` aprende a relação entre essas características e cada letra.
4. Durante o reconhecimento, o sistema mantém as previsões recentes e confirma uma letra apenas quando ela permanece estável e alcança confiança suficiente.

## Limitações

- Não reconhece sinais dinâmicos como J, H, X ou Z em todas as variantes.
- Não representa todas as letras ou configurações regionais da Libras.
- Pode apresentar erros com iluminação inadequada, fundo complexo ou pessoas não representadas no conjunto de treino.
- A acurácia do conjunto de treino não garante desempenho em situações reais.
- A datilologia não deve ser tratada como um tradutor completo da Libras.

## Dados e privacidade

Colete imagens ou dados biométricos somente com consentimento dos participantes. Informe a finalidade da coleta, limite o uso ao projeto acadêmico e evite publicar dados pessoais sem autorização.

## Execução em outros sistemas

Os scripts foram preparados para Windows, mas podem precisar de ajustes no parâmetro `cv2.CAP_DSHOW` em Linux ou macOS. Cada sistema também deve usar uma versão de Python compatível com as versões das dependências.

## Licença

Defina uma licença antes de distribuir o projeto publicamente. Sem um arquivo de licença, o código continua protegido pelos direitos padrão do autor no GitHub.