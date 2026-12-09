import os
import pickle
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = os.path.join("dataset", "dados_libras.csv")
MODEL_PATH = "modelo_libras.pkl"

if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
    raise FileNotFoundError(
        "O arquivo de dados está vazio. Execute coletar_dados.py e pressione ESPAÇO com a mão detectada."
    )

try:
    df = pd.read_csv(CSV_PATH).dropna()
except pd.errors.EmptyDataError:
    raise FileNotFoundError(
        "O arquivo de dados está vazio. Execute coletar_dados.py e pressione ESPAÇO com a mão detectada."
    )

if df.empty:
    raise ValueError("Nenhum exemplo válido foi encontrado no CSV.")

if "letra" not in df.columns:
    raise ValueError("O CSV não contém a coluna 'letra'.")

X = df.drop(columns=["letra"])
y = df["letra"].astype(str).str.upper().str.strip()

contagem = y.value_counts()
print("\nQuantidade de exemplos por classe:")
print(contagem.sort_index())

classes_validas = contagem[contagem >= 2].index
mascara = y.isin(classes_validas)
df = df[mascara]
X = df.drop(columns=["letra"])
y = y[mascara]

if y.nunique() < 2:
    raise ValueError("Colete pelo menos 2 letras diferentes, com no mínimo 2 exemplos por letra.")

menor_classe = int(y.value_counts().min())
numero_classes = int(y.nunique())
teste_valido = len(y) - numero_classes >= numero_classes
if menor_classe < 2 or not teste_valido:
    raise ValueError("Exemplos insuficientes para treino estratificado. Colete pelo menos 2 exemplos por letra.")

# Mantém exemplos de cada classe nos conjuntos de treino e teste.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

modelo = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
modelo.fit(X_train, y_train)

predicoes = modelo.predict(X_test)
print(f"\nAcurácia no conjunto de teste: {accuracy_score(y_test, predicoes) * 100:.2f}%")
print("\nRelatório por letra:")
print(classification_report(y_test, predicoes, zero_division=0))

with open(MODEL_PATH, "wb") as arquivo:
    pickle.dump(modelo, arquivo)

print(f"\nModelo salvo em: {MODEL_PATH}")
print("Agora execute: python libras.py")
