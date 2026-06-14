import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

datos = pd.read_csv("Iris.csv")

entradas = datos.iloc[:, 1:5].values
etiquetas = datos["Species"].values

# Hiperparámetros
neuronas_ocultas = int(input("Ingrese el numero de neuronas: "))
tasa_aprendizaje = float(input("Ingrese la tasa de aprendizaje: "))
epocas = int(input("Ingrese el numero maximo de epocas: "))

# Codificar etiquetas
codificador = LabelEncoder()
salidas = codificador.fit_transform(etiquetas)
salidas_onehot = np.eye(len(np.unique(salidas)))[salidas]

# Dividir dataset 80/20
X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
    entradas, salidas_onehot, test_size=0.2, random_state=42, stratify=salidas
)

# Normalizacion
minimos = X_entrenamiento.min(axis = 0)
maximos = X_entrenamiento.max(axis = 0)

def normalizar(X):
    return (X - minimos) / (maximos - minimos)

X_entrenamiento = normalizar(X_entrenamiento)
X_prueba = normalizar(X_prueba)

# K-means para calcular los centros
kmedias = KMeans(n_clusters = neuronas_ocultas, random_state = 0)
kmedias.fit(X_entrenamiento)
centros = kmedias.cluster_centers_

# Calcular desviaciones sigma
desviaciones = []
for i in range(neuronas_ocultas):
    distancias_centros = [np.linalg.norm(centros[i] - centros[j]) 
                          for j in range(neuronas_ocultas) if j != i]
    sigma = np.mean(distancias_centros)
    desviaciones.append(sigma)
desviaciones = np.array(desviaciones)

# Funcion RBF
def rbf(x, centro, sigma):
    return np.exp(-np.linalg.norm(x - centro) ** 2 / (2 * sigma ** 2))

def calcular_Z(X):
    Z = np.zeros((X.shape[0], neuronas_ocultas))
    for i, x in enumerate(X):
        for j, centro in enumerate(centros):
            Z[i, j] = rbf(x, centro, desviaciones[j])
    return Z

# Entrenamiento supervisado
Z_entrenamiento = calcular_Z(X_entrenamiento)
pesos = np.random.rand(neuronas_ocultas, y_entrenamiento.shape[1])  # pesos iniciales

for epoca in range(epocas):
    # salida actual
    salida = Z_entrenamiento.dot(pesos)
    error = y_entrenamiento - salida
    # actualizar pesos
    pesos += tasa_aprendizaje * Z_entrenamiento.T.dot(error) / len(X_entrenamiento)

# Entrenamiento
salida_entrenamiento = Z_entrenamiento.dot(pesos)
predicciones_entrenamiento = np.argmax(salida_entrenamiento, axis=1)
reales_entrenamiento = np.argmax(y_entrenamiento, axis=1)
precision_entrenamiento = np.mean(predicciones_entrenamiento == reales_entrenamiento) * 100

# Prueba
Z_prueba = calcular_Z(X_prueba)
salida_prueba = Z_prueba.dot(pesos)
predicciones_prueba = np.argmax(salida_prueba, axis=1)
reales_prueba = np.argmax(y_prueba, axis=1)
precision_prueba = np.mean(predicciones_prueba == reales_prueba) * 100

print(f"Porcentaje de acierto: {precision_prueba:.2f}%")